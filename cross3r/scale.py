"""Metric scale from the satellite view.

The network predicts the satellite's ground sampling sat_mpp in model units per pixel of its input. When the
original satellite image's ground resolution is known (metres per pixel, or its ground width in metres), the input's
metres per pixel follow from the centre square crop and the resize to the input size, and

    metres per model unit = (metres per input pixel) / sat_mpp.
"""


def original_m_per_px(orig_size, sat_m_per_px=None, sat_width_m=None):
    """Metres per pixel of the original satellite image, from exactly one of sat_m_per_px (given directly) and
    sat_width_m (the ground width of the whole original image, left edge to right edge)."""
    if (sat_m_per_px is None) == (sat_width_m is None):
        raise ValueError("give exactly one of sat_m_per_px and sat_width_m")
    if sat_m_per_px is not None:
        value = float(sat_m_per_px)
    else:
        value = float(sat_width_m) / float(orig_size[0])
    if not value > 0:
        raise ValueError(f"the satellite ground resolution must be positive, got {value}")
    return value


def input_m_per_px(orig_size, crop_box, size, sat_m_per_px=None, sat_width_m=None):
    """Metres per pixel of the network input made from the satellite image: the original image's metres per pixel
    times the crop side over the input size (load_view crops the centred square and resizes it to size x size)."""
    side = float(crop_box[2] - crop_box[0])
    return original_m_per_px(orig_size, sat_m_per_px, sat_width_m) * side / float(size)


def metres_per_unit(sat_mpp_pred, m_per_px_input):
    """Metres per model unit: the input's metres per pixel over the predicted model units per pixel."""
    sat_mpp_pred = float(sat_mpp_pred)
    if not sat_mpp_pred > 0:
        raise ValueError(f"predicted sat_mpp must be positive, got {sat_mpp_pred}")
    return float(m_per_px_input) / sat_mpp_pred


def metres_per_unit_for(info, sat_mpp_pred, sat_m_per_px=None, sat_width_m=None):
    """metres_per_unit for a satellite view loaded by load_view (its info) and the network's sat_mpp for it."""
    m_px = input_m_per_px(info["orig_size"], info["crop_box"], info["size"], sat_m_per_px, sat_width_m)
    return metres_per_unit(sat_mpp_pred, m_px)
