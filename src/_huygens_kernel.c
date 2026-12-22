/*
 * Fast Huygens-Fresnel kernel build for azimuthal order l=0.
 *
 * Fused loop: computes J_0, phases, and demodulation in a single pass
 * over the output matrix — no temporary N×N arrays.
 *
 * Uses the system libm j0() for Bessel evaluation (well-optimized on
 * Apple Silicon, double-precision accurate).
 *
 * Compile on macOS:
 *   clang -O3 -march=native -shared -fPIC _huygens_kernel.c -o _huygens_kernel.dylib -lm
 */

#define _XOPEN_SOURCE 600  /* for j0() declaration */
#include <math.h>
#include <stddef.h>


/* ================================================================
 * Kernel builders
 * ================================================================
 *
 * Output: K is a complex128 array stored as interleaved doubles
 *         K[2*(i*N_in + j)]     = real part
 *         K[2*(i*N_in + j) + 1] = imaginary part
 *
 * The demodulated kernel for l=0 is:
 *   K_demod[i,j] = (-i) * (k/dz) * J_0(k*ro*ri/dz)
 *                  * exp(i*[k*(dz-d_nom) + k*(ri^2+ro^2)/(2*dz)])
 *                  * exp(-ik*ro^2/(2*R_out))   [phase_out demod]
 *                  * exp(+ik*ri^2/(2*R_in))    [conj(phase_in) demod]
 *
 * Total phase phi:
 *   phi = k*(dz-d_nom) + k*(ri^2+ro^2)/(2*dz) + k*ri^2*inv_2R_in - k*ro^2*inv_2R_out
 *
 * Since (-i)*exp(i*phi) = exp(i*(phi - pi/2)):
 *   Re = (k/dz)*J_0 * sin(phi)
 *   Im = -(k/dz)*J_0 * cos(phi)
 */


/* Flat surfaces: z_sag_out = z_sag_in = 0, so dz = d_nominal (constant) */
void build_kernel_l0_flat(
    const double *r_out, const double *r_in,
    int N_out, int N_in,
    double k, double d_nominal,
    double inv_2R_in, double inv_2R_out,
    double *K)
{
    double k_over_dz = k / d_nominal;
    double k_over_2dz = k / (2.0 * d_nominal);
    double phase_j_coeff = k_over_2dz + k * inv_2R_in;

    for (int i = 0; i < N_out; i++) {
        double ro = r_out[i];
        double ro2 = ro * ro;
        double phi_i = (k_over_2dz - k * inv_2R_out) * ro2;
        double k_ro_over_dz = k_over_dz * ro;

        int row_off = 2 * i * N_in;
        for (int jj = 0; jj < N_in; jj++) {
            double ri = r_in[jj];
            double ri2 = ri * ri;

            double arg = k_ro_over_dz * ri;
            double j0_val = j0(arg);

            double phase = phi_i + phase_j_coeff * ri2;

            double s = sin(phase);
            double c = cos(phase);

            double amp = k_over_dz * j0_val;
            K[row_off + 2 * jj]     = amp * s;
            K[row_off + 2 * jj + 1] = -amp * c;
        }
    }
}


/* Flat surfaces with integration weights baked in:
 * K_rw[i,j] = K_demod[i,j] * r_in[j] * weights[j] */
void build_kernel_l0_flat_weighted(
    const double *r_out, const double *r_in,
    int N_out, int N_in,
    double k, double d_nominal,
    double inv_2R_in, double inv_2R_out,
    const double *rw,
    double *K)
{
    double k_over_dz = k / d_nominal;
    double k_over_2dz = k / (2.0 * d_nominal);
    double phase_j_coeff = k_over_2dz + k * inv_2R_in;

    for (int i = 0; i < N_out; i++) {
        double ro = r_out[i];
        double ro2 = ro * ro;
        double phi_i = (k_over_2dz - k * inv_2R_out) * ro2;
        double k_ro_over_dz = k_over_dz * ro;

        int row_off = 2 * i * N_in;
        for (int jj = 0; jj < N_in; jj++) {
            double ri = r_in[jj];
            double ri2 = ri * ri;

            double arg = k_ro_over_dz * ri;
            double j0_val = j0(arg);

            double phase = phi_i + phase_j_coeff * ri2;

            double s = sin(phase);
            double c = cos(phase);

            double amp = k_over_dz * j0_val * rw[jj];
            K[row_off + 2 * jj]     = amp * s;
            K[row_off + 2 * jj + 1] = -amp * c;
        }
    }
}


/* General case: curved surfaces (z_sag_out, z_sag_in may be nonzero) */
void build_kernel_l0(
    const double *r_out, const double *r_in,
    const double *z_sag_out, const double *z_sag_in,
    int N_out, int N_in,
    double k, double d_nominal,
    double inv_2R_in, double inv_2R_out,
    double *K)
{
    for (int i = 0; i < N_out; i++) {
        double ro = r_out[i];
        double zo = z_sag_out[i];
        double ro2 = ro * ro;
        double phi_out = -k * ro2 * inv_2R_out;

        int row_off = 2 * i * N_in;
        for (int jj = 0; jj < N_in; jj++) {
            double ri = r_in[jj];
            double zi = z_sag_in[jj];
            double ri2 = ri * ri;
            double dz = d_nominal + zo - zi;

            double arg = k * ro * ri / dz;
            double j0_val = j0(arg);

            double phase = k * (dz - d_nominal)
                         + k * (ri2 + ro2) / (2.0 * dz)
                         + phi_out
                         + k * ri2 * inv_2R_in;

            double amp = (k / dz) * j0_val;
            K[row_off + 2 * jj]     = amp * sin(phase);
            K[row_off + 2 * jj + 1] = -amp * cos(phase);
        }
    }
}
