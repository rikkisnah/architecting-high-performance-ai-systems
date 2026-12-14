# Chapter 10, "Burn-in, Validation, and Commissioning"
# Section: Checking the fabric with RDMA and NCCL tests (Checking link health at every layer of the fabric, before you measure bandwidth)
# Maps RDMA devices to interfaces, then reads the physical layer, the FEC
# histogram, and the NIC's own PCIe link. Run on both ends of every link, before
# and after each test. Needs ConnectX NICs with mlxlink (MFT), ibdev2netdev, and
# the rdma tool. mlx5_0 is an example device name.

# Map RDMA devices to interfaces, then check state and rate on every port
ibdev2netdev
rdma link                                # expect ACTIVE and LINK_UP on every RDMA port

# Physical layer: module info, counters and BER, eye opening
mlxlink -d mlx5_0 -m -c -e

# FEC histogram: bins with many corrected bits mean a marginal cable
mlxlink -d mlx5_0 --rx_fec_histogram --show_histogram

# The NIC's own PCIe link and error counters
mlxlink -d mlx5_0 --port_type PCIE -c
