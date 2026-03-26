"""
Configuration loader for SimpleCNNClassifier
Supports loading config from YAML file (optional)
"""

import os
from typing import Dict, Any, Optional
from dataclasses import dataclass, field

# Optional YAML import
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


@dataclass
class DataConfig:
    """Data configuration"""
    train_dir: str = "dataset_reduced/train"
    val_dir: str = "dataset_reduced/val"
    test_dir: str = "dataset_reduced/val"
    image_size: int = 224
    num_workers: int = 4
    augment: bool = True


@dataclass
class ModelConfig:
    """Model configuration"""
    name: str = "SimpleCNN"
    in_channels: int = 3
    num_classes: int = 2
    dropout: float = 0.5
    compile: bool = False


@dataclass
class TrainingConfig:
    """Training configuration"""
    epochs: int = 50
    batch_size: int = 32
    lr: float = 0.001
    weight_decay: float = 0.0001
    optimizer: str = "adam"
    scheduler: str = "plateau"
    early_stopping_enabled: bool = True
    early_stopping_patience: int = 10
    save_best_only: bool = True
    log_interval: int = 10


@dataclass
class DeviceConfig:
    """Device configuration"""
    type: str = "auto"
    use_amp: bool = False


@dataclass
class CheckpointConfig:
    """Checkpoint configuration"""
    save_dir: str = "checkpoints"
    resume: Optional[str] = None


@dataclass
class LoggingConfig:
    """Logging configuration"""
    level: str = "INFO"
    use_tensorboard: bool = False
    log_dir: str = "logs"


@dataclass
class InferenceConfig:
    """Inference configuration"""
    batch_size: int = 32
    save_predictions: bool = True
    output_dir: str = "results"


@dataclass
class Config:
    """Main configuration class"""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    device: DeviceConfig = field(default_factory=DeviceConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)


def load_config(config_path: str = "config.yaml") -> Config:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to YAML config file
    
    Returns:
        Config object
    """
    config = Config()
    
    if not HAS_YAML:
        print("Warning: PyYAML not available, using default config")
        return config
    
    if not os.path.exists(config_path):
        print(f"Config file not found: {config_path}, using default config")
        return config
    
    with open(config_path, 'r') as f:
        data = yaml.safe_load(f)
    
    if data is None:
        return config
    
    # Update config from YAML
    if 'data' in data:
        for key, value in data['data'].items():
            if hasattr(config.data, key):
                setattr(config.data, key, value)
    
    if 'model' in data:
        for key, value in data['model'].items():
            if hasattr(config.model, key):
                setattr(config.model, key, value)
    
    if 'training' in data:
        for key, value in data['training'].items():
            if key == 'early_stopping' and isinstance(value, dict):
                config.training.early_stopping_enabled = value.get('enabled', True)
                config.training.early_stopping_patience = value.get('patience', 10)
            elif hasattr(config.training, key):
                setattr(config.training, key, value)
    
    if 'device' in data:
        for key, value in data['device'].items():
            if hasattr(config.device, key):
                setattr(config.device, key, value)
    
    if 'checkpoint' in data:
        for key, value in data['checkpoint'].items():
            if hasattr(config.checkpoint, key):
                setattr(config.checkpoint, key, value)
    
    if 'logging' in data:
        for key, value in data['logging'].items():
            if hasattr(config.logging, key):
                setattr(config.logging, key, value)
    
    if 'inference' in data:
        for key, value in data['inference'].items():
            if hasattr(config.inference, key):
                setattr(config.inference, key, value)
    
    return config


def save_config(config: Config, save_path: str):
    """
    Save configuration to YAML file
    
    Args:
        config: Config object
        save_path: Path to save YAML file
    """
    if not HAS_YAML:
        print("Warning: PyYAML not available, cannot save config")
        return
    
    data = {
        'data': {
            'train_dir': config.data.train_dir,
            'val_dir': config.data.val_dir,
            'test_dir': config.data.test_dir,
            'image_size': config.data.image_size,
            'num_workers': config.data.num_workers,
            'augment': config.data.augment,
        },
        'model': {
            'name': config.model.name,
            'in_channels': config.model.in_channels,
            'num_classes': config.model.num_classes,
            'dropout': config.model.dropout,
            'compile': config.model.compile,
        },
        'training': {
            'epochs': config.training.epochs,
            'batch_size': config.training.batch_size,
            'lr': config.training.lr,
            'weight_decay': config.training.weight_decay,
            'optimizer': config.training.optimizer,
            'scheduler': config.training.scheduler,
            'early_stopping': {
                'enabled': config.training.early_stopping_enabled,
                'patience': config.training.early_stopping_patience,
            },
            'save_best_only': config.training.save_best_only,
            'log_interval': config.training.log_interval,
        },
        'device': {
            'type': config.device.type,
            'use_amp': config.device.use_amp,
        },
        'checkpoint': {
            'save_dir': config.checkpoint.save_dir,
            'resume': config.checkpoint.resume,
        },
        'logging': {
            'level': config.logging.level,
            'use_tensorboard': config.logging.use_tensorboard,
            'log_dir': config.logging.log_dir,
        },
        'inference': {
            'batch_size': config.inference.batch_size,
            'save_predictions': config.inference.save_predictions,
            'output_dir': config.inference.output_dir,
        },
    }
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    
    print(f"Config saved to: {save_path}")


# Example usage
if __name__ == "__main__":
    # Load config
    config = load_config("config.yaml")
    
    # Print config
    print("Configuration:")
    print(f"  Data: {config.data}")
    print(f"  Model: {config.model}")
    print(f"  Training: {config.training}")
    print(f"  Device: {config.device}")
    
    # Save config
    save_config(config, "config_example.yaml")
