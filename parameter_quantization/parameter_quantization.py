from parameter_setting import parameter_setting as ps
def quantize_state_Jam(state):

    channel,jamPower = state
    # Create value-to-index mapping dictionaries.
    jam_index_map = {value: idx for idx, value in enumerate(ps.jamChannelSet)}
    channel_index_map = {value: idx for idx, value in enumerate(ps.jamPowerSet)}

    # Look up the corresponding indices.
    i = jam_index_map.get(channel)
    j = channel_index_map.get(jamPower)

    # Check for invalid input values.
    if i is None or j is None:
        raise ValueError("Invalid jamPower or channel value")

    # Compute the combination index.
    return i * len(ps.jamPowerSet) + j

