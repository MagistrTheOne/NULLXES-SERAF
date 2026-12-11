import logging


def configure_logging() -> logging.Logger:
    """Configure stderr diagnostics for the CLI, leaving stdout available for JSON."""
    logger = logging.getLogger("seraf")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
