from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Rover identity
    ROVER_ID: str = Field(
        default="rover-01", description="Identifier for this edge platform instance"
    )

    # Database
    DATABASE_URL: str = Field(
        default="sqlite+aiosqlite:///./edge_weed.db",
        description="Database connection URL (PostgreSQL in production, SQLite for local dev)",
    )

    # MQTT
    MQTT_BROKER_HOST: str = Field(default="localhost", description="MQTT Broker Host")
    MQTT_BROKER_PORT: int = Field(default=1883, description="MQTT Broker Port")
    MQTT_USERNAME: str = Field(
        default="edgeweed_operator", description="Authenticated MQTT Username"
    )
    MQTT_PASSWORD: str = Field(
        default="edgeweed_dev_password", description="Authenticated MQTT Password"
    )

    # MLOps
    MLFLOW_TRACKING_URI: str = Field(
        default="http://localhost:5000", description="MLflow tracking URI"
    )

    # Hardware & Simulation
    SIMULATE_HARDWARE: bool = Field(
        default=True,
        description="Flag to toggle HAL between simulator and real hardware bindings",
    )
    DETECTOR_ONNX_PATH: str = Field(
        default="models/yolov8n_distilled.onnx",
        description="Path to distilled student ONNX model",
    )

    # Uncertainty & Gating Thresholds
    NOVELTY_COSINE_THRESHOLD: float = Field(
        default=0.65,
        description="Cosine similarity threshold below which candidate is considered novel",
    )
    TEMPORAL_CONSISTENCY_FRAMES: int = Field(
        default=3,
        description="Minimum consecutive frames required to confirm candidate",
    )
    TERRAIN_TILT_THRESHOLD_DEG: float = Field(
        default=15.0,
        description="Pitch/Roll tilt threshold in degrees above which decisions are suppressed",
    )
    WHEEL_SLIP_THRESHOLD_PCT: float = Field(
        default=25.0,
        description="Wheel slip ratio percentage above which decisions are suppressed",
    )

    # Adaptation
    SLOW_INJECTION_MEMORY_BUDGET_MB: float = Field(
        default=512.0,
        description="Memory budget headroom for slow path low-rank adapter injection",
    )

    # Security
    JWT_SECRET: str = Field(
        default="dev_insecure_jwt_secret_for_local_testing_only_32_chars",
        description="Secret key for JWT generation/validation",
    )
    ENVIRONMENT: str = Field(
        default="development",
        description="Environment name: development, staging, production",
    )

    # Frontend connection endpoints
    NEXT_PUBLIC_API_URL: str = Field(default="http://localhost:8000")
    NEXT_PUBLIC_WS_URL: str = Field(default="ws://localhost:8000/api/telemetry/live")


settings = Settings()
