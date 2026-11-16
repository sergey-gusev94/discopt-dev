"""Feature availability fixed at the first import; unavailable features stay off."""
import os

NEIGHBORHOOD_TOURS = "DISCOPT_NEIGHBORHOOD_TOURS"
NEIGHBORHOOD_TOURS_AVAILABLE = os.environ.get(NEIGHBORHOOD_TOURS, "0") == "1"


def neighborhood_tours_enabled():
    """A startup-on feature can be disabled between calls, but not added later."""
    return NEIGHBORHOOD_TOURS_AVAILABLE and os.environ.get(NEIGHBORHOOD_TOURS, "0") == "1"
