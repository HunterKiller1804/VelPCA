# Input data

VelPCA reads four files per halo from `data/halos/Halo_XX/`
(XX = 02, 05, 07, 08, 09, 10, 12, 14, 15, 17, 20). They are not stored in
this repository because they are large (about 3.6 GB for all eleven halos).

**Prepared inputs:** not online yet. The [Zenodo catalogue release](https://doi.org/10.5281/zenodo.25245920)
contains the output catalogues. The links below point to the original models.

**Original source:** the eleven Bullock & Johnston (2005) stellar-halo models,
as distributed with the Galaxia data release (Sharma et al. 2011,
<http://galaxia.sourceforge.net>). The halo files are also listed at
<http://user.astro.columbia.edu/~kvj/halos/>.

## The four files

### `phase_space.csv`

One row per tracer inside the radial shell 50 < R <= 300 kpc. Two layouts
are accepted:

- **Six columns** (Halos 05, 07, 08, 09, 10, 12, 14, 15, 17): `x_kpc`, `y_kpc`,
  `z_kpc`, `vx_kms`, `vy_kms`, `vz_kms`.
- **Full layout** (Halos 02 and 20): the first line starts with `#` and the file
  also carries `l_rad`, `b_rad`, `parallax_uas`, `mu_lstar_uasyr`, `mu_b_uasyr`,
  `vr_kms`, `Rgal_kpc`, `progenitor_id`, `satellite_file_number`,
  `source_particle_row`, `feh`, `alpha_fe`, `age` and `mass`.

| Column | Meaning |
|---|---|
| `x_kpc`, `y_kpc`, `z_kpc` | halo-centred position (kpc) |
| `vx_kms`, `vy_kms`, `vz_kms` | velocity in the halo rest frame (km/s) |
| `satellite_file_number`, `source_particle_row` | which satellite file (`satNNNN.ebf`) and which row in it the tracer came from |
| `progenitor_id` | progenitor (satellite) number |

For the six-column files, each tracer is matched to its row in
`parent_chemistry.csv` by exact position, after both sets of coordinates are
converted to float32; the run stops
if any match is missing or not unique.

The selection itself uses only positions and velocities. Before the run starts,
the code checks that every tracer has a progenitor and chemistry entry; these
labels are then used only after the selection, to describe the result.

### `spatial_xyz.csv`

Columns `x`, `y`, `z`: the same positions in the same row order as
`phase_space.csv`, at the precision used by the spatial PCA step. The code
checks that the two files agree.

### `parent_chemistry.csv`

Every tracer of the halo at all radii, with columns `sat_id`, `sat_file`,
`part_id`, `x`, `y`, `z`, `r`, `feh`, `alpha_fe`. Used to attach [Fe/H] and
[α/Fe] to the selected tracers and to compare them with whole progenitors.

### `progenitor_mapping.json`

Links each satellite file number to its progenitor number (`sources` list).

## Tracers per halo (50 < R <= 300 kpc)

| Halo | Tracers |
|---|---:|
| 02 | 825,711 |
| 05 | 411,755 |
| 07 | 769,096 |
| 08 | 766,271 |
| 09 | 338,588 |
| 10 | 965,450 |
| 12 | 719,061 |
| 14 | 1,132,131 |
| 15 | 904,041 |
| 17 | 748,056 |
| 20 | 838,728 |
| **Total** | **8,418,888** |
