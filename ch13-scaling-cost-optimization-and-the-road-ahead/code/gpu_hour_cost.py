# Chapter 13, "Scaling, Cost Optimization, and the Road Ahead"
# Section: Pricing a GPU-hour from hardware, power, and people
# Prices one GPU-hour that exists, then divides it by the share of paid hours
# that become training progress. Runs alone with Python 3 and no extra packages.
# All inputs are the chapter's illustrative assumptions, not a price quote.

# All-in cost of one GPU-hour that exists, in dollars
capex = 350_000 / 8 / (5 * 8760)            # hardware per GPU-hour
power = 8.0 * 1.3 * 0.08 / 8                # kW x PUE x $/kWh, per GPU
ops   = 350_000 * 0.10 / 8760 / 8           # support allowance per GPU-hour
paid_gpu_hour = capex + power + ops         # 1.00 + 0.10 + 0.50 = 1.60

# Share of paid hours that become training progress
def useful_share(availability, occupancy, job_efficiency):
    return availability * occupancy * job_efficiency

# What the same hour costs once you divide by that share
def cost_per_useful_hour(share):
    return paid_gpu_hour / share

before = useful_share(0.88, 0.70, 0.573)    # inputs explained in the next section
after  = useful_share(0.95, 0.88, 0.946)
print(f"paid ${paid_gpu_hour:.2f}")
print(f"before {before:.1%} useful, ${cost_per_useful_hour(before):.2f}")
print(f"after  {after:.1%} useful, ${cost_per_useful_hour(after):.2f}")
