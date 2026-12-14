#!/usr/bin/env python3
"""The cost and scaling arithmetic behind Chapter 13, kept in one place.

Every number the chapter prints for the illustrative 64-server cluster comes
from these functions, and the figure script draws from them too, so the text,
the tables, and the pictures cannot drift apart. All inputs are illustrative
assumptions, not quotes or measurements. The job-level efficiency and the failure
model are reused from storage_math.py (the Chapter 7 model) so the two chapters agree.

    python3 cost_math.py        # print every derived number
"""
import storage_math as sm7

# The cluster of Chapters 5 to 12: 64 servers, 8 GPUs each.
SERVERS = 64
GPUS_PER_SERVER = 8
GPUS = SERVERS * GPUS_PER_SERVER

# Cost inputs (assumptions). Capex covers the server plus its share of the
# network, storage, racks, and install.
CAPEX_PER_SERVER_USD = 350_000.0
LIFE_YEARS = 5
HOURS_PER_YEAR = 8760
AVG_SERVER_KW = 8.0
NAMEPLATE_SERVER_KW = 10.2
PUE = 1.3
POWER_USD_PER_KWH = 0.08
OPS_FRACTION_OF_CAPEX_PER_YEAR = 0.10  # staff, support contracts, spares

# Where paid hours go: (availability, occupancy). Job efficiency comes from Chapter 7.
BEFORE_AVAILABILITY, BEFORE_OCCUPANCY = 0.88, 0.70
AFTER_AVAILABILITY, AFTER_OCCUPANCY = 0.95, 0.88

# Scaling efficiency by GPU count (assumed weak-scaling-style curve).
SCALING_EFFICIENCY = {128: 0.97, 256: 0.94, 512: 0.90, 1024: 0.83, 2048: 0.74}
RUN_IDEAL_GPU_HOURS = 330_000.0  # work of one training run at 100% efficiency

# Rental prices per GPU-hour (illustrative; check the current price list).
RENT_ON_DEMAND = 4.00
RENT_RESERVED = 2.80

# Network at each step out, per GPU, one direction, GB/s (Figure 13.5).
NVLINK_GB_S = 900.0  # Blackwell NVLink 5: 1.8 TB/s per GPU, both directions
NIC_GB_S = 50.0  # one 400 Gb/s NIC per GPU
SITE_LINK_GBIT_S = 800.0  # assumed inter-site link for the whole cluster
FIBER_US_PER_KM = 5.0  # light in fiber, one way


def life_hours():
    return LIFE_YEARS * HOURS_PER_YEAR


def capex_per_gpu_hour():
    return CAPEX_PER_SERVER_USD / GPUS_PER_SERVER / life_hours()


def power_per_gpu_hour():
    return AVG_SERVER_KW * PUE * POWER_USD_PER_KWH / GPUS_PER_SERVER


def ops_per_gpu_hour():
    per_server_hour = CAPEX_PER_SERVER_USD * OPS_FRACTION_OF_CAPEX_PER_YEAR / HOURS_PER_YEAR
    return per_server_hour / GPUS_PER_SERVER


def paid_gpu_hour():
    """All-in cost of one GPU-hour that exists, whether or not it is used."""
    return capex_per_gpu_hour() + power_per_gpu_hour() + ops_per_gpu_hour()


def job_efficiency_before():
    return sm7.useful_share(sm7.STEP_STARVED_S, sm7.stall_seconds_single_writer(),
                            sm7.BASELINE_INTERVAL_MIN * 60.0)


def job_efficiency_after():
    return sm7.useful_share(sm7.STEP_FIXED_S, sm7.ASYNC_SNAPSHOT_STALL_S,
                            sm7.FIXED_INTERVAL_MIN * 60.0)


def useful_fraction(availability, occupancy, job_efficiency):
    """Share of paid GPU-hours that become training progress."""
    return availability * occupancy * job_efficiency


def useful_before():
    return useful_fraction(BEFORE_AVAILABILITY, BEFORE_OCCUPANCY, job_efficiency_before())


def useful_after():
    return useful_fraction(AFTER_AVAILABILITY, AFTER_OCCUPANCY, job_efficiency_after())


def cost_per_useful_hour(useful):
    return paid_gpu_hour() / useful


def recovery_steps():
    """Cost per useful hour as each earlier chapter's fix is applied in turn.

    The order is a choice (storage, then availability, then scheduling); the
    last step always lands on the same total, but the size of each step
    depends on the order.
    """
    steps = [
        ("Start", BEFORE_AVAILABILITY, BEFORE_OCCUPANCY, job_efficiency_before()),
        ("Chapter 7\nstorage fixes", BEFORE_AVAILABILITY, BEFORE_OCCUPANCY,
         job_efficiency_after()),
        ("Chapters 10, 12\naccept and repair", AFTER_AVAILABILITY, BEFORE_OCCUPANCY,
         job_efficiency_after()),
        ("Chapter 11\nscheduling", AFTER_AVAILABILITY, AFTER_OCCUPANCY,
         job_efficiency_after()),
    ]
    result = []
    for label, availability, occupancy, job_eff in steps:
        useful = useful_fraction(availability, occupancy, job_eff)
        result.append((label, useful, cost_per_useful_hour(useful)))
    return result


def annual_cluster_cost():
    return paid_gpu_hour() * GPUS * HOURS_PER_YEAR


def run_days(gpus):
    eff = SCALING_EFFICIENCY[gpus]
    return RUN_IDEAL_GPU_HOURS / eff / gpus / 24.0


def run_cost(gpus, price_per_gpu_hour=None):
    price = paid_gpu_hour() if price_per_gpu_hour is None else price_per_gpu_hour
    return RUN_IDEAL_GPU_HOURS / SCALING_EFFICIENCY[gpus] * price


def held_share(availability, occupancy):
    """Share of paid GPU-hours during which a job holds the GPU.

    Job efficiency is left out on purpose: storage stalls and checkpoint
    freezes follow the job to rented GPUs too, so the own-versus-rent
    comparison uses only the losses that owning adds.
    """
    return availability * occupancy


def held_before():
    return held_share(BEFORE_AVAILABILITY, BEFORE_OCCUPANCY)


def held_after():
    return held_share(AFTER_AVAILABILITY, AFTER_OCCUPANCY)


def break_even_held_share(rent_price):
    """Held share above which owning beats renting at `rent_price`."""
    return paid_gpu_hour() / rent_price


def own_cost_per_held_hour(share):
    """Cost of one owned GPU-hour that a job holds, at a given held share."""
    return paid_gpu_hour() / share


def it_megawatts(servers):
    """Nameplate IT power for `servers` servers, in MW."""
    return servers * NAMEPLATE_SERVER_KW / 1000.0


def facility_megawatts(servers):
    return it_megawatts(servers) * PUE


def job_mtbf_hours(gpus):
    """Job MTBF if failures scale with GPU count (Chapter 7: 16 h at 512 GPUs)."""
    return sm7.JOB_MTBF_HOURS * sm7.GPUS / gpus


def checkpoint_overhead(gpus, cost_s):
    """Wall-time share lost to checkpoints and rework at Young's optimum interval."""
    mtbf_s = job_mtbf_hours(gpus) * 3600.0
    interval = sm7.young_interval_seconds(cost_s, mtbf_s)
    return sm7.overhead_fraction(cost_s, interval, mtbf_s)


def site_link_per_gpu_gb_s(gpus=GPUS):
    return SITE_LINK_GBIT_S / 8.0 / gpus


def fiber_rtt_ms(km):
    return 2.0 * km * FIBER_US_PER_KM / 1000.0


def main():
    print("capex %.2f  power %.2f  ops %.2f  paid GPU-hour %.2f" % (
        capex_per_gpu_hour(), power_per_gpu_hour(), ops_per_gpu_hour(), paid_gpu_hour()))
    print("annual cluster cost  $%.2f M" % (annual_cluster_cost() / 1e6))
    print("job efficiency before %.1f%% after %.1f%%" % (
        100 * job_efficiency_before(), 100 * job_efficiency_after()))
    print("useful before %.1f%% after %.1f%%" % (100 * useful_before(), 100 * useful_after()))
    for label, useful, cost in recovery_steps():
        print("recovery step %-45s useful %.1f%%  $%.2f" % (label.replace("\n", ": "), 100 * useful, cost))
    print("cost per useful hour before $%.2f after $%.2f" % (
        cost_per_useful_hour(useful_before()), cost_per_useful_hour(useful_after())))
    for n in SCALING_EFFICIENCY:
        print("%5d GPUs  eff %.0f%%  %6.1f days  $%.0f k  (%+.0f%% vs 512)" % (
            n, 100 * SCALING_EFFICIENCY[n], run_days(n), run_cost(n) / 1e3,
            100 * (run_cost(n) / run_cost(512) - 1)))
    print("held share before %.1f%% after %.1f%%  own cost per held hour $%.2f -> $%.2f" % (
        100 * held_before(), 100 * held_after(),
        own_cost_per_held_hour(held_before()), own_cost_per_held_hour(held_after())))
    for label, price in (("on-demand", RENT_ON_DEMAND), ("reserved", RENT_RESERVED)):
        print("%-9s $%.2f  own wins above %.0f%% held" % (label, price, 100 * break_even_held_share(price)))
    print("step out ratios: NVLink to NIC %.0fx, NIC to site link %.0fx" % (
        NVLINK_GB_S / NIC_GB_S, NIC_GB_S / site_link_per_gpu_gb_s()))
    for servers in (64, 256):
        gpus = servers * GPUS_PER_SERVER
        print("%3d servers %4d GPUs  IT %.2f MW  facility %.2f MW  MTBF %.0f h  "
              "ckpt overhead: rank0 %.1f%%, async %.1f%%" % (
                  servers, gpus, it_megawatts(servers), facility_megawatts(servers),
                  job_mtbf_hours(gpus),
                  100 * checkpoint_overhead(gpus, sm7.stall_seconds_single_writer()),
                  100 * checkpoint_overhead(gpus, sm7.ASYNC_SNAPSHOT_STALL_S)))
    print("per-GPU: NVLink %.0f GB/s, NIC %.0f GB/s, site link share %.2f GB/s" % (
        NVLINK_GB_S, NIC_GB_S, site_link_per_gpu_gb_s()))
    print("fiber round trip: 100 km %.1f ms, 1000 km %.0f ms" % (fiber_rtt_ms(100), fiber_rtt_ms(1000)))


if __name__ == "__main__":
    main()
