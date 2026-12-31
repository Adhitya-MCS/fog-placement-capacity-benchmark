"""Minimum number of homogeneous hotspots requiring cloud admission.

Every fog node is eligible. Assign identical hotspots to available CPU/RAM
slots and send the remainder plus any non-hotspots to the unrestricted cloud.
This proves attainability for the hotspot-count objective alone.
"""
import math

FOG = ('L1', 'L2', 'L3')


def hotspot_slot_bound(topology, applications):
    """dict(hotspot_services, slots, upper_bound_fog, lower_bound_cloud, slots_by_tier) atau None bila tidak ada hotspot."""
    hot = [a for a in applications if a.get('hotspot')]
    if not hot:
        return None
    det = [next(m for m in a['module'] if m['type'] == 'MODULE') for a in hot]
    cpu, ram = {round(m['cpu_rate'], 9) for m in det}, {m['RAM'] for m in det}
    if len(cpu) != 1 or len(ram) != 1:
        raise ValueError('Batas bawah mengasumsikan kebutuhan CPU dan RAM hotspot identik')
    d, r = det[0]['cpu_rate'], det[0]['RAM']
    by_tier = {t: 0 for t in FOG}
    for node in topology['entity']:
        if node['type'] in FOG:
            by_tier[node['type']] += max(0, math.floor(min(node['IPT'] / d, node['RAM'] / r) + 1e-9))
    slots = sum(by_tier.values())
    n = len(hot)
    return dict(hotspot_services=n, hotspot_cpu_rate=d, slots=slots, slots_by_tier=by_tier, upper_bound_fog=min(n, slots), lower_bound_cloud=n - min(n, slots))
