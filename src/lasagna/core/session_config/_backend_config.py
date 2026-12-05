"""Backend configuration mixin for session configuration.

Handles vector backend selection and configuration (BYOVDB).
"""

from typing import Any, Dict, Optional


class BackendConfigMixin:
    """Mixin for vector backend configuration.

    Expects the host class to provide:
    - self.get_resolved_config(): method
    - self.patch_config(): method
    """

    def get_vector_backend_config(
        self,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get vector backend configuration for a session."""
        config = self.get_resolved_config(session_id)

        # Get available backends from registry
        try:
            from lasagna.vector_backends import get_available_backends

            available = get_available_backends()
        except ImportError:
            available = ["milvus"]

        return {
            "vector_backend": config.get("vector_backend", "milvus"),
            "vector_backend_config": config.get("vector_backend_config", {}),
            "available_backends": available,
        }
