import ray
import argparse
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.core.columns import Columns
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.tune.logger.json import JsonLoggerCallback
from ray.tune.logger.csv import CSVLoggerCallback
# from ray.tune.logger.tensorboardx import TBXLoggerCallback  # Uncomment if you want TensorBoard
from ray import tune
import warnings
import time
import os
import glob
import torch

# Import from new modular architecture
from vex_core.base_env import MESSAGE_SIZE, VexMultiAgentEnv
from vex_core.config import (
    VexEnvConfig,
    CommunicationOption,
    default_communication_mode,
)
from pushback import PushBackGame
from override import OverrideGame
from vex_custom_model import VexCustomPPO

from vex_model_compile import compile_checkpoint_to_torchscript
from vex_model_test import run_simulation
import sys
import json

OPTION_CRITIC_SWITCHING_COST = 1.0


def _option_critic_termination_loss(
    beta,
    active_action_one_hot,
    advantages,
    loss_mask=None,
):
    if beta.shape != active_action_one_hot.shape:
        raise ValueError(
            "Termination probabilities and active-action mask must have the same shape"
        )
    if beta.shape[:-1] != advantages.shape:
        raise ValueError(
            "Termination probabilities and PPO advantages must share their batch shape"
        )

    active_action_one_hot = active_action_one_hot.to(dtype=beta.dtype)
    active_beta = torch.sum(beta * active_action_one_hot, dim=-1)
    weights = torch.sum(active_action_one_hot, dim=-1)
    if loss_mask is not None:
        weights = weights * loss_mask.to(dtype=weights.dtype)
    return torch.sum(
        active_beta
        * (advantages.detach() + OPTION_CRITIC_SWITCHING_COST)
        * weights
    ) / torch.clamp(torch.sum(weights), min=1.0)


class OptionCriticPPOTorchLearner(PPOTorchLearner):
    def compute_loss_for_module(self, *, module_id, config, batch, fwd_out):
        ppo_loss = super().compute_loss_for_module(
            module_id=module_id,
            config=config,
            batch=batch,
            fwd_out=fwd_out,
        )
        beta = fwd_out["termination_probabilities"]
        termination_loss = _option_critic_termination_loss(
            beta,
            fwd_out["active_action_one_hot"],
            batch[Postprocessing.ADVANTAGES],
            loss_mask=batch.get(Columns.LOSS_MASK),
        )
        self.metrics.log_dict(
            {"option_critic/termination_loss": termination_loss},
            key=module_id,
            window=1,
        )
        return ppo_loss + termination_loss


TRAINING_PHASES = [
    # Phase 1: BOOTSTRAP (The "Silent" Era)
    # Goal: Learn basic robot movement and game mechanics without message noise.
    {"iterations": 100,  "train_encoder": True,  "train_action": True,  "train_message": False, "lr": 0.001,  "entropy": 0.05},

    # Phase 2: TALK ONLY (The "Encoding" Era)
    # Goal: Freeze the good behavior. Now, force the message head to explain 
    # what the robot is doing/seeing.
    {"iterations": 90,  "train_encoder": False, "train_action": False, "train_message": True,  "lr": 0.001,  "entropy": 0.05},

    # Fine tune
    {"iterations": 10,  "train_encoder": True, "train_action": True,  "train_message": True, "lr": 0.00005,  "entropy": 0.005},

    # Phase 3: LISTEN ONLY (The "Coordination" Era)
    # Goal: Keep messages stable. Now, teach the robots to use those messages 
    # to improve their existing policy.
    {"iterations": 90,  "train_encoder": False, "train_action": True,  "train_message": False, "lr": 0.001,  "entropy": 0.03},

    # Fine tune
    {"iterations": 10,  "train_encoder": True, "train_action": True,  "train_message": True, "lr": 0.00005,  "entropy": 0.005},

    # Phase 4: CO-EVOLUTION (The "Bilingual" Era)
    # Goal: Small tweaks to both heads to align the "language" with the "actions."
    {"iterations": 100,  "train_encoder": False, "train_action": True,  "train_message": True,  "lr": 0.0001,  "entropy": 0.02},

    # Phase 5: FINAL POLISH
    # Goal: Train all heads to optimize the policy and communication.
    {"iterations": 100, "train_encoder": True,  "train_action": True,  "train_message": True,  "lr": 0.00005, "entropy": 0.005},
]

# Populated at runtime based on model capabilities (e.g., communication disabled => no message params).
ACTIVE_TRAINING_PHASES = TRAINING_PHASES

# Select the game family used for training.
GAME = "override"
GAME_CLASSES = {
    "pushback": PushBackGame,
    "override": OverrideGame,
}

PUSHBACK_GAMES = {"vexu_skills", "vexu_comp", "vexai_skills", "vexai_comp"}


def get_game_class(game_name):
    return PushBackGame if game_name.lower() in PUSHBACK_GAMES else OverrideGame


def build_active_training_phases(phases, supports_message_params=True):
    """Return phases adjusted to model capabilities, defaulting zero-train phases to action-only."""
    active_phases = []
    action_only_fallback_count = 0

    for phase in phases:
        adjusted_phase = dict(phase)

        if not supports_message_params:
            adjusted_phase["train_message"] = False

        train_encoder = adjusted_phase.get("train_encoder", True)
        train_action = adjusted_phase.get("train_action", True)
        train_message = adjusted_phase.get("train_message", True)

        if not (train_encoder or train_action or train_message):
            # Ensure every phase trains at least one head by defaulting to action-only.
            adjusted_phase["train_action"] = True
            train_action = True
            action_only_fallback_count += 1

        active_phases.append(adjusted_phase)

    if not active_phases:
        raise ValueError("No valid training phases remain after applying model capability filters.")

    if action_only_fallback_count > 0:
        print(f"Converted {action_only_fallback_count} training phase(s) to action-only (no trainable heads).")

    return active_phases

def get_training_phase(iteration, phases):
    """Determine the current training phase settings based on the iteration."""
    total_iters = sum(phase["iterations"] for phase in phases)
    if total_iters > 0:
        iteration = iteration % total_iters

    iters_accumulated = 0
    for phase in phases:
        if iteration < iters_accumulated + phase["iterations"]:
            return phase
        iters_accumulated += phase["iterations"]
    return phases[-1]

def apply_head_training_status_on_learner(learner, phase):
    """Helper function to set specific learning rates for encoder, action and message heads."""
    train_encoder = phase.get("train_encoder", True)
    train_action = phase.get("train_action", True)
    train_message = phase.get("train_message", True)
    base_lr = phase.get("lr", 0.0005)
    new_entropy = phase.get("entropy", 0.05)
    
    # Very small learning rate for "frozen" components to keep momentum alive but prevent large updates
    frozen_lr = 1e-8 
    
    enc_lr = base_lr if train_encoder else frozen_lr
    act_lr = base_lr if train_action else frozen_lr
    msg_lr = base_lr if train_message else frozen_lr
    
    # Update Entropy coefficient
    if hasattr(learner, "entropy_coeff_schedule"):
        print(f"Set entropy coeff schedule for {learner}, Phase: {phase}")
        from ray.rllib.utils.schedules.constant_schedule import ConstantSchedule
        learner.entropy_coeff_schedule = ConstantSchedule(new_entropy, framework="torch")
    
    import torch
    for attr in ["entropy_coeff", "_entropy_coeff"]:
        if hasattr(learner, attr):
            print(f"Set entropy coeff for {learner}, Phase: {phase}")
            val = getattr(learner, attr)
            if isinstance(val, torch.Tensor):
                val.data = torch.tensor(new_entropy, dtype=torch.float32, device=val.device)
            else:
                setattr(learner, attr, new_entropy)

    enc_params = set()
    act_params = set()
    msg_params = set()

    for module_id, module in learner.module.items():
        target_module = module.unwrapped() if hasattr(module, "unwrapped") else module
        
        if hasattr(target_module, "_encoder_net"):
            if hasattr(target_module._encoder_net, "core_net"):
                enc_params.update(target_module._encoder_net.core_net.parameters())
            if hasattr(target_module._encoder_net, "fused_net"):
                enc_params.update(target_module._encoder_net.fused_net.parameters())
            if hasattr(target_module._encoder_net, "gru"):
                enc_params.update(target_module._encoder_net.gru.parameters())
            if hasattr(target_module._encoder_net, "output_net"):
                enc_params.update(target_module._encoder_net.output_net.parameters())
            # comm_net will be added below in msg_params
            print(f"Set encoder params for {module_id}, Phase: {phase}")
        else:
            print(f"Warning: No _encoder_net found for {module_id}")
            
        if hasattr(target_module, "pi"):
            act_params.update(target_module.pi.parameters())
            act_params.update(target_module.termination_head.parameters())
            print(f"Set action params for {module_id}, Phase: {phase}")
        else:
            print(f"Warning: No pi (action head) found for {module_id}")
            
        if hasattr(target_module, "message_head") and target_module.message_head is not None:
            msg_params.update(target_module.message_head.parameters())
            msg_params.update(target_module.attention_unit.parameters())
            msg_params.add(target_module.msg_log_std)
            # Add comm_net to message params group so it trains when message_head trains
            if hasattr(target_module, "_encoder_net") and hasattr(target_module._encoder_net, "comm_net") and target_module._encoder_net.comm_net is not None:
                msg_params.update(target_module._encoder_net.comm_net.parameters())
            print(f"Set message params for {module_id}, Phase: {phase}")
        else:
            print(f"Warning: No message_head found for {module_id}")

    optimizers = []
    
    # Try RLlib V2 Learner API
    if hasattr(learner, "get_optimizers_for_module"):
        try:
            for module_id in learner.module.keys():
                optims = [opt for name, opt in learner.get_optimizers_for_module(module_id=module_id)]
                optimizers.extend(optims)
        except Exception as e:
            print(f"Error getting optimizers via get_optimizers_for_module: {e}")
            
    # Fallback to internal V2 attribute if the public API returned an empty list
    if not optimizers and hasattr(learner, "_named_optimizers"):
        optimizers = list(learner._named_optimizers.values())
        
    # Fallback to older RLlib attribute
    if not optimizers and hasattr(learner, "_optimizers"):
        optimizers = list(learner._optimizers.values())
        
    if not optimizers:
        print(f"Warning: Could not find any optimizers for {learner}. Available attributes: {[a for a in dir(learner) if 'opt' in a.lower()]}")
    else:
        print(f"Found {len(optimizers)} optimizers processing...")
        
    for opt in optimizers:
        all_params = []
        for g in opt.param_groups:
            all_params.extend(g['params'])
        print(f"All params amount ({len(all_params)}), Phase: {phase}")
        
        new_groups = []
        enc_group = {'params': [], 'lr': enc_lr}
        act_group = {'params': [], 'lr': act_lr}
        msg_group = {'params': [], 'lr': msg_lr}
        other_group = {'params': [], 'lr': base_lr}
        
        for p in all_params:
            if p in enc_params:
                p.requires_grad = train_encoder
                enc_group['params'].append(p)
            elif p in act_params:
                p.requires_grad = train_action
                act_group['params'].append(p)
            elif p in msg_params:
                p.requires_grad = train_message
                msg_group['params'].append(p)
            else:
                p.requires_grad = True
                other_group['params'].append(p)                
        if opt.param_groups:
            base_kwargs = {k: v for k, v in opt.param_groups[0].items() if k not in ('params', 'lr')}
            
            # Sanitize kwargs (checkpoint loading sometimes converts floats to 0-d tensors)
            import torch
            for k, v in base_kwargs.items():
                if isinstance(v, torch.Tensor) and v.numel() == 1:
                    base_kwargs[k] = v.item()
                elif isinstance(v, tuple):
                    base_kwargs[k] = tuple(x.item() if isinstance(x, torch.Tensor) and x.numel() == 1 else x for x in v)

            for g in [enc_group, act_group, msg_group, other_group]:
                if g['params']:
                    g.update(base_kwargs)
                    new_groups.append(g)
                    
            opt.param_groups = new_groups

class VexScoreCallback(RLlibCallback):
    """Custom callback to track team scores at the end of each episode and toggle frozen layers."""
    
    def on_algorithm_init(self, *, algorithm, **kwargs):
        """Called when a new algorithm instance has been created."""
        env_config = algorithm.config.env_config
        warm_start = env_config.get("warm_start", False)
        restore_path = env_config.get("restore_path", None)

        if warm_start and not restore_path:
            raise ValueError("--warm-start requires --experiment-path with a valid checkpoint.")

        if warm_start:
            print(f"*** WARM START: Loading weights only from {restore_path} ***")
            import os
            import pickle

            restore_abs = os.path.abspath(restore_path)
            if not restore_abs.startswith("file://"):
                restore_abs_file = "file://" + restore_abs
            else:
                restore_abs_file = restore_abs
                restore_abs = restore_abs.replace("file://", "")

            # Fast path: Extract RLModule weights directly from checkpoint to avoid resource deadlock
            rl_module_dir = os.path.join(restore_abs, "learner_group", "learner", "rl_module")
            fast_load_success = False
            
            if os.path.exists(rl_module_dir):
                policy_ids = [d for d in os.listdir(rl_module_dir) if os.path.isdir(os.path.join(rl_module_dir, d))]
                multi_agent_state = {}

                for policy_id in policy_ids:
                    pkl_path = os.path.join(rl_module_dir, policy_id, "module_state.pkl")
                    if os.path.exists(pkl_path):
                        with open(pkl_path, 'rb') as f:
                            multi_agent_state[policy_id] = pickle.load(f)
                        print(f"Loaded {len(multi_agent_state[policy_id])} weight tensors for {policy_id}")

                if multi_agent_state:
                    algorithm.set_weights(multi_agent_state)
                    print("Successfully injected raw RLModule weights for warm start.")
                    fast_load_success = True
                    
            if not fast_load_success:
                print("Fallback: Using full Algorithm restore (warning: may hang if cluster resources are exhausted)")
                from ray.rllib.algorithms.algorithm import Algorithm
                temp_algo = Algorithm.from_checkpoint(restore_abs_file)
                try:
                    algorithm.set_weights(temp_algo.get_weights())
                finally:
                    temp_algo.stop()
                print("Successfully loaded weights via Algorithm fallback for warm start.")

        phase = get_training_phase(0, ACTIVE_TRAINING_PHASES)
        algorithm.learner_group.foreach_learner(
            lambda learner: apply_head_training_status_on_learner(learner, phase)
        )

        enc_status = "TRAINING" if phase.get("train_encoder", True) else "FROZEN"
        action_status = "TRAINING" if phase.get("train_action", True) else "FROZEN"
        msg_status = "TRAINING" if phase.get("train_message", True) else "FROZEN"
        print(f"  [Init] Phase Config: Encoder [{enc_status}] | Action [{action_status}] | Message [{msg_status}] | LR: {phase.get('lr', 0.0005)} | Ent: {phase.get('entropy', 0.05)}")

    def on_episode_end(self, *, episode, env_runner, metrics_logger, env, env_index, rl_module, **kwargs):
        """Called at the end of each episode to log team scores."""
        try:
            # Unwrap the OrderEnforcing wrapper to get the actual VexMultiAgentEnv
            wrapped_env = env.envs[env_index]
            actual_env = wrapped_env.env if hasattr(wrapped_env, 'env') else wrapped_env
            
            # Use the already-computed score stored in the env (updated each step)
            if hasattr(actual_env, 'score') and actual_env.score:
                red = actual_env.score.get('red', 0)
                blue = actual_env.score.get('blue', 0)
                
                metrics_logger.log_value("red_team_score_mean", red)
                metrics_logger.log_value("blue_team_score_mean", blue)
        except Exception:
            pass  # Silently ignore errors

    def on_train_result(self, *, algorithm, metrics_logger, result, **kwargs):
        """Called after each training iteration to print scores and toggle frozen layers."""
        env_runner_results = result.get("env_runners", {})
        episode_return = env_runner_results.get("episode_return_mean")
        iteration = result.get("training_iteration", 0)
        env_config = algorithm.config.env_config
        randomize = (
            env_config.get("randomize", True)
            and iteration < env_config.get("randomize_until_iteration", 0)
        )
        algorithm.env_runner_group.foreach_env_runner(
            lambda env_runner: set_env_runner_randomization(env_runner, randomize)
        )
        
        red_mean = env_runner_results.get("red_team_score_mean")
        blue_mean = env_runner_results.get("blue_team_score_mean")
        
        if red_mean is not None and episode_return is not None:
            print(f"[Iter {iteration}] Red Score Mean: {red_mean:.1f}, Blue Score Mean: {blue_mean:.1f}, Episode Return Mean: {episode_return:.1f}")
        elif episode_return is not None:
            print(f"[Iter {iteration}] Episode Return Mean: {episode_return:.1f}")
            
        # Toggle frozen heads
        phase = get_training_phase(iteration, ACTIVE_TRAINING_PHASES)
        algorithm.learner_group.foreach_learner(
            lambda learner: apply_head_training_status_on_learner(learner, phase)
        )

        enc_status = "TRAINING" if phase.get("train_encoder", True) else "FROZEN"
        action_status = "TRAINING" if phase.get("train_action", True) else "FROZEN"
        msg_status = "TRAINING" if phase.get("train_message", True) else "FROZEN"
        print(f"  -> Phase Config: Encoder [{enc_status}] | Action [{action_status}] | Message [{msg_status}] | LR: {phase.get('lr', 0.0005)} | Ent: {phase.get('entropy', 0.05)}")
            
        sys.stdout.flush()


def set_env_runner_randomization(env_runner, randomize):
    """Update randomization on environments owned by a new-API EnvRunner."""
    if env_runner.env is None:
        return
    for env in env_runner.env.envs:
        env.unwrapped.randomize = randomize


def env_creator(config=None):
    """Create environment instance for RLlib registration."""
    config = config or {}
    game_name = config.get("game", "override")
    
    # Handle backward compatibility
    if "communication_mode" in config:
        comm_val = config["communication_mode"]
        if isinstance(comm_val, CommunicationOption):
            communication_mode = comm_val
        else:
            try:
                communication_mode = CommunicationOption(comm_val)
            except ValueError:
                communication_mode = CommunicationOption.NONE
    else:
        enable_comm = config.get("enable_communication", True)
        communication_mode = (
            default_communication_mode(game_name)
            if enable_comm and default_communication_mode(game_name) != CommunicationOption.NONE
            else CommunicationOption.ATTENTION
            if enable_comm
            else CommunicationOption.NONE
        )

    deterministic = config.get("deterministic", True)

    env_config = VexEnvConfig(
        game_name=game_name,
        render_mode=None,
        experiment_path=config.get("experiment_path", "vex_model_training"),
        randomize=config.get("randomize", True),
        communication_mode=communication_mode,
        deterministic=deterministic,
        copy_message_dropout_prob=float(config.get("copy_message_dropout_prob", 0.1)),
        use_path_planner=False,
    )

    game_class = get_game_class(game_name)
    game = game_class.get_game(
        game_name,
        communication_mode=communication_mode,
        deterministic=deterministic,
    )
    return VexMultiAgentEnv(
        game=game,
        config=env_config,
    )


# Policy mapping function to assign agents to policies.
def policy_mapping_fn(agent_id, episode):
    return "shared_policy" # Use the same policy for all agents
    # return agent_id # Change to agent_id if you want to use different policies for each agent


def find_latest_checkpoint(experiment_directory: str):
    """Find the latest RLlib checkpoint directory under experiment_directory."""
    checkpoint_candidates = []

    primary_pattern = os.path.join(experiment_directory, "PPO_VEX*", "checkpoint_*")
    checkpoint_candidates.extend(glob.glob(primary_pattern))

    if not checkpoint_candidates:
        fallback_pattern = os.path.join(experiment_directory, "**", "checkpoint_*")
        checkpoint_candidates.extend(glob.glob(fallback_pattern, recursive=True))

    checkpoint_dirs = [p for p in checkpoint_candidates if os.path.isdir(p)]
    if not checkpoint_dirs:
        return None

    def checkpoint_sort_key(path):
        base = os.path.basename(path)
        try:
            idx = int(base.split("_")[-1])
        except (ValueError, IndexError):
            idx = -1
        return (idx, os.path.getmtime(path))

    return max(checkpoint_dirs, key=checkpoint_sort_key)


def apply_training_metadata_overrides(args, metadata, explicit_cli_flags):
    """Override CLI args with values from training_metadata.json unless explicitly set via CLI."""
    metadata_to_arg = {
        "learning_rate": ("learning_rate", ["--learning-rate"]),
        "learning_rate_final": ("learning_rate_final", ["--learning-rate-final"]),
        "discount_factor": ("discount_factor", ["--discount-factor"]),
        "entropy": ("entropy", ["--entropy"]),
        "entropy_final": ("entropy_final", ["--entropy-final"]),
        "game": ("game", ["--game"]),
        "communication_mode": ("communication_mode", ["--communication-mode"]),
        "randomize": ("randomize", ["--randomize", "--no-randomize"]),
        "deterministic": ("deterministic", ["--deterministic", "--no-deterministic"]),
        "num_iters": ("num_iters", ["--num-iters"]),
        "copy_message_dropout_prob": ("copy_message_dropout_prob", ["--copy-message-dropout-prob"]),
    }

    for metadata_key, (arg_name, cli_flags) in metadata_to_arg.items():
        if metadata_key in metadata and not any(flag in explicit_cli_flags for flag in cli_flags):
            setattr(args, arg_name, metadata[metadata_key])


def get_explicit_cli_flags(raw_argv):
    """Return set of explicitly provided long-form CLI flags from argv."""
    explicit_flags = set()
    for token in raw_argv:
        if not token.startswith("--"):
            continue
        flag = token.split("=", 1)[0]
        explicit_flags.add(flag)
    return explicit_flags

if __name__ == "__main__":
    # Suppress excessive experiment checkpoint warnings completely
    os.environ["TUNE_WARN_EXCESSIVE_EXPERIMENT_CHECKPOINT_SYNC_THRESHOLD_S"] = "0"
    
    # Suppress deprecation warnings from RLlib internal code
    os.environ["PYTHONWARNINGS"] = "ignore::DeprecationWarning"
    
    # Suppress gymnasium precision/space warnings (RLlib internal env creation)
    warnings.filterwarnings("ignore", module="gymnasium")


    
    # Get parameters from command line arguments
    parser = argparse.ArgumentParser(description="Train multiple agents concurrently.")
    VexEnvConfig.add_cli_args(
        parser,
        communication_mode=None,
        experiment_path="",
        copy_message_dropout_prob=0.1,
    )
    parser.add_argument('--learning-rate', type=float, default=0.0005, help='Learning rate')  # Default: 0.0005
    parser.add_argument('--learning-rate-final', type=float, default=0.00005,
                        help='Final learning rate for linear schedule (if not set, learning rate is constant)')
    parser.add_argument('--discount-factor', type=float, default=0.98, help='Discount factor')  # Default: 0.98
    parser.add_argument('--entropy', type=float, default=0.05, help='Entropy coefficient')  # Default: 0.05
    parser.add_argument('--entropy-final', type=float, default=0.005,
                        help='Final entropy coefficient for linear schedule (if not set, entropy is constant)')

    parser.add_argument('--cpus-per-task', type=int, default=1, help='Number of CPUs per task')  # Default: 1
    parser.add_argument('--num-iters', type=int, default=None, help='Total number of iterations to run, overriding the sum of training phases')
    parser.add_argument('--job-id', type=str, default="", help='SLURM job ID')  # Job ID for logging
    parser.add_argument('--num-gpus', type=int, default=0, help='Number of GPUs to use')
    parser.add_argument('--partition', type=str, default="teaching", help='SLURM partition to use')
    parser.add_argument('--algorithm', type=str, default="PPO", help='Algorithm to use for training')
    parser.add_argument('--verbose', type=int, default=1, help='Verbosity mode: 0 = silent, 1 = default, 2 = verbose')
    parser.add_argument('--warm-start', action='store_true', help='Load weights from checkpoint but reset optimizer and iteration count')

    explicit_cli_flags = get_explicit_cli_flags(sys.argv[1:])
    args = parser.parse_args()

    restore_path = None
    restore_experiment_directory = args.experiment_path
    if restore_experiment_directory:
        restore_experiment_directory = os.path.abspath(restore_experiment_directory)
        
        metadata = VexEnvConfig.read_from_metadata(restore_experiment_directory)
        if metadata:
            apply_training_metadata_overrides(args, metadata, explicit_cli_flags)
        else:
            print(f"Warning: No training metadata found under {restore_experiment_directory}; using CLI/default parameters.")

        restore_path = find_latest_checkpoint(restore_experiment_directory)
        if restore_path:
            print(f"Found latest checkpoint: {restore_path}")
        else:
            print(f"Warning: No checkpoint directories found under {restore_experiment_directory}; training will start fresh.")

    if (
        args.communication_mode is None
        and default_communication_mode(args.game) == CommunicationOption.NONE
    ):
        args.communication_mode = CommunicationOption.ATTENTION

    env_config_obj = VexEnvConfig.from_args(args)

    supports_message_params = env_config_obj.communication_mode != CommunicationOption.NONE
    ACTIVE_TRAINING_PHASES = build_active_training_phases(
        TRAINING_PHASES,
        supports_message_params=supports_message_params,
    )

    print("Training parameters:")
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")

    print("Initializing training configuration...")
    # Register your environment with RLlib so it can be created by name
    register_env("VEX_Multi_Agent_Env", env_creator)

    # Create a temporary instance to retrieve observation and action spaces for a sample agent.
    temp_env = env_creator({
        "game": env_config_obj.game_name,
        "randomize": env_config_obj.randomize,
        "communication_mode": env_config_obj.communication_mode.value,
        "deterministic": env_config_obj.deterministic,
        "copy_message_dropout_prob": env_config_obj.copy_message_dropout_prob,
    })

    # Get observation and action spaces for module spec
    sample_agent = temp_env.possible_agents[0]
    obs_space = temp_env.observation_space(sample_agent)
    act_space = temp_env.action_space(sample_agent)
    core_obs_size = temp_env.game.get_game_observation_space(sample_agent).shape[0]
    if env_config_obj.communication_mode == CommunicationOption.ATTENTION:
        communication_dim = MESSAGE_SIZE
    elif env_config_obj.communication_mode == CommunicationOption.COPY:
        team = temp_env.game.get_team_for_agent(sample_agent)
        teammate_count = sum(
            1
            for other in temp_env.possible_agents
            if other != sample_agent and temp_env.game.get_team_for_agent(other) == team
        )
        communication_dim = core_obs_size * teammate_count
    else:
        communication_dim = 0
    
    # Initialize Ray with GPU detection and runtime environment config
    ray.init(
        ignore_reinit_error=True, 
        include_dashboard=False,
        runtime_env={
            "env_vars": {
                "RAY_max_restarts": "0"  # Disable actor restarts
            }
        }
    )

    # Import RLModule specs for new API
    from ray.rllib.core.rl_module.rl_module import RLModuleSpec
    
    # Detect available GPUs
    num_gpus_available = int(ray.available_resources().get("GPU", 0))
    print(f"GPUs detected by Ray: {num_gpus_available}")

    all_agents = temp_env.possible_agents
    configured_policy_ids = sorted({policy_mapping_fn(agent_id, None) for agent_id in all_agents})
    if not configured_policy_ids:
        raise ValueError("No policies were produced by policy_mapping_fn.")
    print(f"Configured policy IDs: {configured_policy_ids}")
    train_batch_size_per_learner = 4096
    num_env_runners = args.cpus_per_task - 1

    if args.num_iters is not None:
        num_iters = args.num_iters
        print(f"Total training iterations: {num_iters} (from args)")
    else:
        num_iters = sum(phase["iterations"] for phase in ACTIVE_TRAINING_PHASES)
        print(f"Total training iterations: {num_iters} (from ACTIVE_TRAINING_PHASES)")

    randomize_until_iteration = (num_iters + 2) // 3

    print("Using custom callback for LR and entropy scheduling based on iterations.")

    # RLlib new API: schedules must be provided directly via `lr` and
    # `entropy_coeff` (not via deprecated *_schedule fields). Pass the initial values.
    lr_config_value = ACTIVE_TRAINING_PHASES[0]["lr"]
    entropy_config_value = ACTIVE_TRAINING_PHASES[0]["entropy"]
    
    # Configure the RLlib Trainer using PPO with new API stack
    config = (
        PPOConfig()
        .api_stack(
            enable_rl_module_and_learner=True,
            enable_env_runner_and_connector_v2=True,
        )
        .environment(
            env="VEX_Multi_Agent_Env",
            env_config={
                "randomize": env_config_obj.randomize,
                "randomize_until_iteration": randomize_until_iteration,
                "game": env_config_obj.game_name,
                "communication_mode": env_config_obj.communication_mode.value,
                "deterministic": env_config_obj.deterministic,
                "copy_message_dropout_prob": env_config_obj.copy_message_dropout_prob,
                "warm_start": args.warm_start,
                "restore_path": restore_path,
            }
        )
        .framework("torch")  # change to "tf" for TensorFlow
        .resources(
            num_gpus=0,  # Don't assign GPUs at top level with new API
        )
        .learners(
            num_learners=1 if num_gpus_available > 0 else 0,  # Use 1 GPU learner if available
            num_gpus_per_learner=1 if num_gpus_available > 0 else 0,  # Assign GPU to learner
            learner_class=OptionCriticPPOTorchLearner,
        )
        .env_runners(
            num_env_runners=num_env_runners,
            batch_mode="complete_episodes",  # Collect complete episodes, not fragments
            rollout_fragment_length="auto",  # Let RLlib calculate the optimal fragment length
            sample_timeout_s=60.0,
        )
        .multi_agent(
            policies=set(configured_policy_ids),  # Define policy IDs from mapping function
            policy_mapping_fn=policy_mapping_fn,
            policies_to_train=list(configured_policy_ids),
        )
        .rl_module(
            rl_module_spec=RLModuleSpec(
                module_class=VexCustomPPO,  # Use custom model with clean architecture
                observation_space=obs_space,
                action_space=act_space,
                model_config={
                    "communication_mode": env_config_obj.communication_mode.value,
                    "communication_dim": communication_dim,
                }  # Model architecture defined in vex_custom_model.py
            )
        )
        .fault_tolerance(
            max_num_env_runner_restarts=0,  # Disable env runner restarts to avoid object store issues
        )
        .training(
            lr=lr_config_value,
            gamma=args.discount_factor,
            entropy_coeff=entropy_config_value,
            train_batch_size_per_learner=train_batch_size_per_learner,
        )
        .callbacks(VexScoreCallback)  # Track team scores
        .debugging(log_level="ERROR")  # Reduce logging verbosity
    )

    start_time = time.time()
    print(f"Training started at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")
    sys.stdout.flush()
    # Determine the output directory
    script_directory = os.path.dirname(os.path.abspath(__file__))
    if args.job_id:
        output_directory = os.path.join(script_directory, "job_results", f"job_{args.job_id}")
    else:
        output_directory = os.path.join(script_directory, "vex_model_training")  # Default directory if no job ID is provided

    # Generate experiment name with timestamp so we know the trial directory upfront
    experiment_name = f"PPO_{time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime())}"
    experiment_dir = os.path.join(output_directory, experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)
    print(f"Experiment directory: {experiment_dir}")

    # Save game metadata early (before training starts)
    metadata = {
        "game": env_config_obj.game_name,
        "training_phases": ACTIVE_TRAINING_PHASES,
        "base_training_phases": TRAINING_PHASES,
        "discount_factor": args.discount_factor,
        "randomize": env_config_obj.randomize,
        "randomize_until_iteration": randomize_until_iteration,
        "num_iters": num_iters,
        "source_experiment_directory": restore_experiment_directory,
        "restored_checkpoint_path": restore_path,
        "communication_mode": env_config_obj.communication_mode.value,
        "deterministic": env_config_obj.deterministic,
        "copy_message_dropout_prob": env_config_obj.copy_message_dropout_prob,
        "start_time": time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()),
    }
    metadata_path = os.path.join(experiment_dir, "training_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved training metadata to {metadata_path}")

    # Calculate checkpoint frequency - ensure at least one checkpoint is created
    # Checkpoint at the end and at reasonable intervals
    checkpoint_freq = max(1, min(5, num_iters))  # Every 5 iters, but at least once
    print(f"Checkpoint frequency: every {checkpoint_freq} iterations")

    # Prepare restore parameter if an experiment directory was provided
    if restore_path:
        print(f"Restoring from checkpoint: {restore_path}")

    # Prepare the actual tune restore parameter
    # IF warm_start is True, we pass None to tune.run so it thinks it's a fresh start
    tune_restore_path = None if args.warm_start else restore_path
    checkpoint_metric = "env_runners/episode_return_mean"

    # Run the training process with logger callbacks
    analysis = tune.run(
        "PPO",
        name=experiment_name,  # Use our pre-generated experiment name
        config=config.to_dict(),
        storage_path=output_directory,
        checkpoint_freq=checkpoint_freq,
        checkpoint_at_end=True,
        keep_checkpoints_num=1,  # Keep 1 best checkpoint
        checkpoint_score_attr=checkpoint_metric,  # Use this metric for best checkpoint
        sync_config=tune.SyncConfig(
            sync_period=300,  # Sync every 5 minutes instead of constantly
        ),
        stop={"training_iteration": num_iters},
        callbacks=[
            JsonLoggerCallback(),
            CSVLoggerCallback(),
            #TBXLoggerCallback(),
        ],
        log_to_file=False,
        metric=checkpoint_metric,
        mode="max",
        verbose=args.verbose,  # Use the verbosity level from the argument
        restore=tune_restore_path,  # Resume from checkpoint if provided
    )

    print(f"Training completed at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")
    print(f"Total training time: {time.time() - start_time:.2f} seconds")

    # Specify the nested metric explicitly; best_checkpoint may use a stale/default
    # unqualified metric when reading results from older Tune runs.
    best_trial = analysis.get_best_trial(metric=checkpoint_metric, mode="max")
    best_checkpoint = (
        analysis.get_best_checkpoint(
            trial=best_trial,
            metric=checkpoint_metric,
            mode="max",
        )
        if best_trial is not None
        else None
    )
    best_checkpoint_path = best_checkpoint.path if best_checkpoint is not None else find_latest_checkpoint(experiment_dir)
    if best_checkpoint_path is None:
        raise RuntimeError(
            f"No checkpoint was found in {experiment_dir}. "
            "Check checkpoint settings or trial logs before compilation."
        )
    
    print(f"Saving results to: {experiment_dir}")

    compile_checkpoint_to_torchscript(temp_env.game, best_checkpoint_path, experiment_dir, env_config=env_config_obj)
    missing_exports = [
        os.path.join(experiment_dir, f"{policy_id}.pt2")
        for policy_id in configured_policy_ids
        if not os.path.isfile(os.path.join(experiment_dir, f"{policy_id}.pt2"))
    ]
    if missing_exports:
        raise RuntimeError(
            "Checkpoint compilation did not produce model exports for "
            f"{configured_policy_ids}: {missing_exports}"
        )

    # Shutdown Ray
    ray.shutdown()
    
    # Run the test script automatically via imported function
    print(f"Running automated testing for 1000 iterations...")
    try:
        test_config = VexEnvConfig(
            game_name=env_config_obj.game_name,
            render_mode=None, # Explicitly set to None to avoid rendering during training
            experiment_path=experiment_dir,
            randomize=env_config_obj.randomize,
            communication_mode=env_config_obj.communication_mode,
            deterministic=env_config_obj.deterministic,
            copy_message_dropout_prob=env_config_obj.copy_message_dropout_prob,
            use_path_planner=True,
        )
        run_simulation(
            config=test_config,
            iterations=1000,
            test_communication_mode=env_config_obj.communication_mode
        )
        test_results_path = os.path.join(experiment_dir, "results.csv")
        if not os.path.isfile(test_results_path):
            raise RuntimeError(
                f"Automated testing returned without writing results to {test_results_path}. "
                "Check the model-loading output for an earlier error."
            )
        print("Automated testing complete.")
    except Exception as e:
        print(f"Automated testing failed: {e}")
        raise
