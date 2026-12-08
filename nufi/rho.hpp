/*
 * Copyright (C) 2022 Matthias Kirchhart and Paul Wilhelm
 *
 * This file is part of NuFI, a solver for the Vlasov–Poisson equation.
 *
 * NuFI is free software; you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free
 * Software Foundation; either version 3, or (at your option) any later
 * version.
 *
 * NuFI is distributed in the hope that it will be useful, but WITHOUT ANY
 * WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
 * FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
 * details.
 *
 * You should have received a copy of the GNU General Public License along with
 * NuFI; see the file COPYING.  If not see http://www.gnu.org/licenses.
 */

#ifndef NUFI_RHO_HPP
#define NUFI_RHO_HPP

#include <armadillo>
#include <mpi.h>

#include <iostream>

#include <nufi/fields.hpp>
#include <nufi/misc.hpp>
#include <nufi/stopwatch.hpp>

namespace nufi
{
namespace dim1
{
namespace periodic
{

template <typename real, size_t order>
real eval_ftilda( size_t n, real x, real u,
                  const real *coeffs, const config_t<real> &conf/* , 
                  bool is_electron = true  */)
{
    if ( n == 0 ) return conf.f0(x,u);

    const size_t stride_x = 1;
    const size_t stride_t = stride_x*(conf.Nx + order - 1);

    real Ex;
    const real *c;

    //real q = (-1)*(is_electron) + (!is_electron)/conf.Mr;
    real qm = conf.q / conf.m;

    // We omit the initial half-step.

    while ( --n )
    {
        x  = x - conf.dt*u;
        c  = coeffs + n*stride_t;
        Ex = /* q */qm*eval<real,order,1>(x,c,conf);
        u  = u + conf.dt*Ex;
    }

    // The final half-step.
    x -= conf.dt*u;
    c  = coeffs + n*stride_t;
    Ex = /* q */qm*eval<real,order,1>(x,c,conf);
    u += 0.5*conf.dt*Ex;

    return conf.f0(x,u);
}

template <typename real, size_t order>
real eval_f( size_t n, real x, real u, 
             const real *coeffs, const config_t<real> &conf/* , 
             bool is_electron = true  */)
{
    if ( n == 0 ) return conf.f0(x,u);

    const size_t stride_x = 1;
    const size_t stride_t = stride_x*(conf.Nx + order - 1);

    real Ex;
    const real *c;

    //real q = (-1)*(is_electron) + (!is_electron)/conf.Mr;
    real qm = conf.q / conf.m;

    // Initial half-step.
    c  = coeffs + n*stride_t;
    Ex = /* q */qm*eval<real,order,1>( x, c, conf );  // Careful: eval uses phi, for which we have E(x) = -d/dx phi(x)
    u += 0.5*conf.dt*Ex;

    while ( --n )
    {
        x -= conf.dt*u;
        c  = coeffs + n*stride_t;
        Ex = /* q */qm*eval<real,order,1>( x, c, conf );
        u += conf.dt*Ex;
    }

    // Final half-step.
    x -= conf.dt*u;
    c  = coeffs + n*stride_t;
    Ex = /* q */qm*eval<real,order,1>( x, c, conf );
    u += 0.5*conf.dt*Ex;

    return conf.f0(x,u);
}

template <typename real, size_t order>
void eval_char_map( size_t n, real& x, real& u, 
             const real *coeffs, const config_t<real> &conf/* , 
             bool is_electron = true  */)
{
    if ( n > 0) {
        const size_t stride_x = 1;
        const size_t stride_t = stride_x*(conf.Nx + order - 1);

        real Ex;
        const real *c;

        //real q = (-1)*(is_electron) + (!is_electron)/conf.Mr;
        real qm = conf.q / conf.m;

        // Initial half-step.
        c  = coeffs + n*stride_t;
        Ex = /* q */qm*eval<real,order,1>( x, c, conf );
        u += 0.5*conf.dt*Ex;

        while ( --n )
        {
            x -= conf.dt*u;
            c  = coeffs + n*stride_t;
            Ex = /* q */qm*eval<real,order,1>( x, c, conf );
            u += conf.dt*Ex;
        }

        // Final half-step.
        x -= conf.dt*u;
        c  = coeffs + n*stride_t;
        Ex = /* q */qm*eval<real,order,1>( x, c, conf );
        u += 0.5*conf.dt*Ex;
    }
}


template <typename real, size_t order>
real eval_f_on_grid( size_t n, size_t index_x, size_t index_u,
             const real *coeffs, const config_t<real> &conf/* , bool is_electron = true  */)
{
	real x = conf.x_min + index_x*conf.dx;
	real u = conf.u_min + index_u*conf.du;

    if ( n == 0 ) return conf.f0(x,u);

    const size_t stride_x = 1;
    const size_t stride_t = stride_x*(conf.Nx + order - 1);

    real Ex;
    const real *c;

    //real q = (-1)*(is_electron) + (!is_electron)/conf.Mr;
    real qm = conf.q / conf.m;

    // Initial half-step.
    c  = coeffs + n*stride_t;
    Ex = /* q */qm*eval<real,order,1>( x, c, conf );
    u += 0.5*conf.dt*Ex;

    while ( --n )
    {
        x -= conf.dt*u;
        c  = coeffs + n*stride_t;
        Ex = /* q */qm*eval<real,order,1>( x, c, conf );
        u += conf.dt*Ex;
    }

    // Final half-step.
    x -= conf.dt*u;
    c  = coeffs + n*stride_t;
    Ex = /* q */qm*eval<real,order,1>( x, c, conf );
    u += 0.5*conf.dt*Ex;

    return conf.f0(x,u);
}


template <typename real, size_t order>
real eval_rho( size_t n, size_t i, const real *coeffs, const config_t<real> &conf )
{
    const real x = conf.x_min + i*conf.dx; 
    const real du = (conf.u_max-conf.u_min) / conf.Nu;
    const real u_min = conf.u_min + 0.5*du;

    real rho = 0;
    for ( size_t ii = 0; ii < conf.Nu; ++ii )
        rho += eval_ftilda<real,order>( n, x, u_min + ii*du, coeffs, conf );
    rho = 1 - du*rho; 

    return rho;
}

template <typename real, size_t order>
real eval_rho_single_species( size_t n, size_t i, const real *coeffs, 
                                const config_t<real> &conf/* , bool is_electron = true  */)
{
    const real x = conf.x_min + i*conf.dx; 
    const real du = (conf.u_max-conf.u_min) / conf.Nu;
    const real u_min = conf.u_min + 0.5*du;

    real rho = 0;
    for ( size_t ii = 0; ii < conf.Nu; ++ii )
    {
        rho += eval_ftilda<real,order>( n, x, u_min + ii*du, coeffs, conf/* , is_electron  */);
    }
    rho *= du; 

    return rho;
}



namespace adaptive
{

template <typename real, size_t order>
real sub_integral_eval_rho_adaptive_trapezoidal_simpson_rule( size_t n, real x, const real *coeffs, 
                const config_t<real> &conf, real u_left, real u_right, real f_left, real f_right, 
                size_t depth)
{
	real u_middle = 0.5 * (u_left + u_right);
	real f_middle = eval_ftilda<real,order>( n, x, u_middle, coeffs, conf);
	real du = u_right - u_left;

	real QT = 0.5 * du * (f_left + f_right);
	real QS = 1.0 / 6.0 * du * (f_left + 4 * f_middle + f_right);

	if(QS < conf.tol_QS_0){
		// If QS=0, then also QT=0 as f>=0 everywhere. Thus we can return the value here.
		return QS;
	}

	if(std::abs(QT - QS)/QS < conf.tol_QS_QT_rel_diff || depth >= conf.max_depth_integration){
		// If relative integration error is lower than tolerance or maximum depth is reached return value
		// computed using Simpson quadrature rule.
		return QS;
	} else{
		// Else split integral once more.
		return sub_integral_eval_rho_adaptive_trapezoidal_simpson_rule<real,order>( n, x, coeffs, conf, u_left, u_middle, f_left, f_middle, depth+1)
			+ sub_integral_eval_rho_adaptive_trapezoidal_simpson_rule<real,order>( n, x, coeffs, conf, u_middle, u_right, f_middle, f_right, depth+1);
	}
}


template <typename real, size_t order>
real eval_rho_adaptive_trapezoidal_simpson_rule( size_t n, real x, const real *coeffs, const config_t<real> &conf,
											real& u_min, real& u_max, bool check_velocity_cut_off = false)
{
	// Check u_min and u_max for feasibility. If need be extend boundaries and re-check
	// until value of f again under tolerance. Note that the support should at most extend by the (maximum)
	// value of E at x in between this and the previous time-step.
    const size_t stride_x = 1;
    const size_t stride_t = stride_x*(conf.Nx + order - 1);
	real f_left = eval_ftilda<real,order>( n, x, u_min, coeffs, conf);
	real f_right = eval_ftilda<real,order>( n, x, u_max, coeffs, conf);
	if(n>0 && check_velocity_cut_off){
		// Don't test for initial time-step.
		const real *c;
		c  = coeffs + (n-1)*stride_t;
		real E_abs = std::abs(eval<real,order,1>( x, c, conf ));

		while(f_left > conf.tol_cut_off_velocity_supp){
			u_min -= 1.1 * conf.dt * E_abs;
			f_left = eval_ftilda<real,order>( n, x, u_min, coeffs, conf);
		}
		while(f_right > conf.tol_cut_off_velocity_supp){
			u_max += 1.1 * conf.dt * E_abs;
			f_right = eval_ftilda<real,order>( n, x, u_max, coeffs, conf);
		}
	}

	// Compute integral.
	real rho = 0;
	real du = (u_max - u_min) / conf.Nu;
	real u_left = u_min;
	real u_right = u_min + du;
	real fl = f_left;
	real fr = eval_ftilda<real,order>( n, x, u_right, coeffs, conf);
	rho += sub_integral_eval_rho_adaptive_trapezoidal_simpson_rule<real,order>( n, x, coeffs, conf, u_left, u_right, fl, fr, 1);
	for(size_t i  = 1; i < conf.Nu-1; i++){
		u_left = u_min + i * du;
		u_right = u_left + du;
		fl = fr;
		fr = eval_ftilda<real,order>( n, x, u_right, coeffs, conf);
		rho += sub_integral_eval_rho_adaptive_trapezoidal_simpson_rule<real,order>( n, x, coeffs, conf, u_left, u_right, fl, fr, 1);
	}
	fl = fr;
	fr = f_right;
	rho += sub_integral_eval_rho_adaptive_trapezoidal_simpson_rule<real,order>( n, x, coeffs, conf, u_left, u_right, fl, fr, 1);

	return rho;
}

template <typename real, size_t order>
real eval_rho_simpson( size_t n, size_t i, const real *coeffs, const config_t<real> &conf )
{
    const real x = conf.x_min + i*conf.dx;
    const real du = (conf.u_max-conf.u_min) / conf.Nu;
    const real u_min = conf.u_min + 0.5*du;

    real rho = 0;

    real c_left = 1.0 /6.0;
    real c_mid = 4.0 / 6.0;
    real c_right = 1.0 /6.0;

    real left = u_min;
	real mid = left + 0.5*du;
	real right = left + du;
    real f_left = eval_ftilda<real,order>( n, x, left, coeffs, conf );
    real f_mid = eval_ftilda<real,order>( n, x, mid, coeffs, conf );
    real f_right = eval_ftilda<real,order>( n, x, right, coeffs, conf );
    rho += c_left*f_left + c_mid*f_mid + c_right*f_right;
    for ( size_t ii = 1; ii < conf.Nu; ++ii )
    {
    	left = u_min + ii*du;
    	mid = left + 0.5*du;
		right = left + du;

	    real f_left = f_right;
	    real f_mid = eval_ftilda<real,order>( n, x, mid, coeffs, conf );
	    real f_right = eval_ftilda<real,order>( n, x, right, coeffs, conf );

		rho += c_left*f_left + c_mid*f_mid + c_right*f_right;
    }

    return 1 - du*rho;
}
}

namespace redux_1x2v
{

template <typename real, size_t order>
real eval_f_nufi_ham_lie_fBE_1x2v(size_t n, real x, real u, real v,
    const std::vector<real>& coeffs_Ex, const std::vector<real>& coeffs_Ey, 
    const std::vector<real>& coeffs_Bz, const std::vector<real>& coeffs_jx_hat,
    const std::vector<real>& coeffs_jy_hat, const config_t<real>& conf)
{
    const size_t dim = 1;
    const size_t Nx_ext = conf.Nx + order - 1;
    const size_t Nspace = Nx_ext;
    const size_t stride_spatial = 1;
    const size_t stride_comp = dim * stride_spatial;
    const size_t stride_t = stride_comp * Nspace;

    real q_over_m = conf.q / conf.m;

    for (; n > 0; n--) {

        real Bz = eval<real, order>(x,&coeffs_Bz[(n-1)*stride_t],conf);
        real Ex = eval<real, order>(x,&coeffs_Ex[(n-1)*stride_t],conf);
        real Ey = eval<real, order>(x,&coeffs_Ey[(n-1)*stride_t],conf);
        real jx_hat = eval<real, order>(x,&coeffs_jx_hat[(n-1)*stride_t],conf);
        real jy_hat = eval<real, order>(x,&coeffs_jy_hat[(n-1)*stride_t],conf);

        // Apply the correction to E2
        Ex -= conf.dt * jx_hat;
        Ey -= conf.dt * jy_hat;

        // Add the curl(B) term for E2
        Ey -= conf.dt * eval<real,order,1>(x,&coeffs_Bz[(n-1)*stride_t],conf);

        u -= conf.dt * q_over_m * Ex;
        v -= conf.dt * q_over_m * Ey;

        // exact rotation
        Bz *= -conf.dt*q_over_m;
        if(std::abs(Bz) > 1e-12){
            // Else the exp(J_B) = Identity.
            real alpha = std::sin(std::abs(Bz))/std::abs(Bz);
            real beta = (1 - std::cos(std::abs(Bz)))/std::abs(Bz);

            real u_old = u;
            real v_old = v;

            u = u_old + alpha * v_old * Bz - beta * Bz*Bz*u_old;
            v = v_old - alpha * u_old * Bz - beta * Bz*Bz*v_old;
        }

        // Strang Split magnetic rotation.
        /* v -= 0.5 * conf.dt * q_over_m * u * Bz;
        u += conf.dt * q_over_m * v * Bz;
        v -= 0.5 * conf.dt * q_over_m * u * Bz; */

        // Update x.
        x -= conf.dt * u;
    }

    return conf.f0_1x2v(x, u, v);
}

template <typename real, size_t order>
void eval_j_hat(size_t n, std::vector<real>& jx_hat, std::vector<real>& jy_hat, const std::vector<real>& coeffs_Ex, 
    const std::vector<real>& coeffs_Ey, const std::vector<real>& coeffs_Bz, 
    const std::vector<real>& coeffs_jx_hat, const std::vector<real>& coeffs_jy_hat,
    const config_t<real> &conf )
{
    #pragma omp parallel for
    for(size_t l = 0; l < conf.Nx; l++){
        
        real x = conf.x_min + l*conf.dx; 

        real sum0 = 0, sum1 = 0;
        #pragma omp parallel for collapse(2) reduction(+:sum0,sum1)
        for(size_t iu = 0; iu < conf.Nu; iu++)
        for(size_t iv = 0; iv < conf.Nv; iv++){
            real u = conf.u_min + (iu + 0.5) * conf.du;
            real v = conf.v_min + (iv + 0.5) * conf.dv;

            real f_half = eval_f_nufi_ham_lie_fBE_1x2v<real,order>(n, x - 0.5*conf.dt*u, u, v, coeffs_Ex, coeffs_Ey, coeffs_Bz, coeffs_jx_hat, coeffs_jy_hat, conf );

            sum0 += u * f_half;
            sum1 += v * f_half;
        }
        jx_hat[l] = conf.q * sum0 * conf.du * conf.dv;
        jy_hat[l] = conf.q * sum1 * conf.du * conf.dv;
    }
}

template <typename real, size_t order>
void eval_rho(size_t n, std::vector<real>& rho, const std::vector<real>& coeffs_Ex, 
    const std::vector<real>& coeffs_Ey, const std::vector<real>& coeffs_Bz, 
    const std::vector<real>& coeffs_jx_hat, const std::vector<real>& coeffs_jy_hat,
    const config_t<real> &conf )
{
    #pragma omp parallel for
    for(size_t l = 0; l < conf.Nx; l++){
        real x = conf.x_min + l*conf.dx; 

        real sum0 = 0;
        #pragma omp parallel for collapse(2) reduction(+:sum0)
        for(size_t iu = 0; iu < conf.Nu; iu++)
        for(size_t iv = 0; iv < conf.Nv; iv++){
            real u = conf.u_min + (iu + 0.5) * conf.du;
            real v = conf.v_min + (iv + 0.5) * conf.dv;

            real f = eval_f_nufi_ham_lie_fBE_1x2v<real,order>(n, x, u, v, coeffs_Ex, coeffs_Ey, coeffs_Bz, coeffs_jx_hat, coeffs_jy_hat, conf );

            sum0 += f;
        }
        
        rho[l] = conf.q * sum0 * conf.du * conf.dv;
    }
}


template <typename real, size_t order>
real eval_f_nufi_ham_lie_Hf_HB_HE_1x2v(size_t n, real x, real u, real v,
    const std::vector<real>& coeffs_Ex, const std::vector<real>& coeffs_Ey, 
    const std::vector<real>& coeffs_Bz, const config_t<real>& conf)
{
    const size_t dim = 1;
    const size_t Nx_ext = conf.Nx + order - 1;
    const size_t Nspace = Nx_ext;
    const size_t stride_spatial = 1;
    const size_t stride_comp = dim * stride_spatial;
    const size_t stride_t = stride_comp * Nspace;

    real q_over_m = conf.q / conf.m;

    for (; n > 0; n--) {

        real Ex = eval<real, order>(x,&coeffs_Ex[(n)*stride_t],conf);
        real Ey = eval<real, order>(x,&coeffs_Ey[(n)*stride_t],conf);
        real Bz = eval<real, order>(x,&coeffs_Bz[(n-1)*stride_t],conf);


        u -= conf.dt * q_over_m * Ex;
        v -= conf.dt * q_over_m * Ey;

        // exact rotation
        Bz *= -conf.dt*q_over_m;
        if(std::abs(Bz) > 1e-12){
            // Else the exp(J_B) = Identity.
            real u_old = u;
            real v_old = v;
            const real theta = Bz;
            const real abs_theta = std::abs(theta);
            const real alpha = std::sin(abs_theta) / abs_theta;
            const real beta  = (1 - std::cos(abs_theta)) / (abs_theta * abs_theta);

            u = u_old + alpha * v_old * theta - beta * theta * theta * u_old;
            v = v_old - alpha * u_old * theta - beta * theta * theta * v_old;
        }

        // Update x.
        x -= conf.dt * u;
    }

    return conf.f0_1x2v(x, u, v);
}

template <typename real, size_t order>
void eval_rho_ham_lie_Hf_HB_HE_1x2v(size_t n, std::vector<real>& rho, 
    const std::vector<real>& coeffs_Ex, const std::vector<real>& coeffs_Ey, 
    const std::vector<real>& coeffs_Bz, const config_t<real> &conf )
{
    #pragma omp parallel for
    for(size_t l = 0; l < conf.Nx; l++){
        real x = conf.x_min + l*conf.dx; 

        real sum0 = 0;
        #pragma omp parallel for collapse(2) reduction(+:sum0)
        for(size_t iu = 0; iu < conf.Nu; iu++)
        for(size_t iv = 0; iv < conf.Nv; iv++){
            real u = conf.u_min + (iu + 0.5) * conf.du;
            real v = conf.v_min + (iv + 0.5) * conf.dv;

            real f = eval_f_nufi_ham_lie_Hf_HB_HE_1x2v<real,order>(n, x, u, v, coeffs_Ex, coeffs_Ey, coeffs_Bz, conf );

            sum0 += f;
        }
        
        rho[l] = conf.q * sum0 * conf.du * conf.dv;
    }
}


inline int fourier_mode_1d(size_t m, size_t N)
{
    if (m <= N / 2) return static_cast<int>(m);
    return static_cast<int>(m) - static_cast<int>(N);
}

template <size_t order>
void eval_j_time_integral_Hf_exact_1x2v_fourier(
    size_t n_state,
    std::vector<double>& jx_hat_re,
    std::vector<double>& jx_hat_im,
    std::vector<double>& jy_hat_re,
    std::vector<double>& jy_hat_im,
    const std::vector<double>& coeffs_Ex,
    const std::vector<double>& coeffs_Ey,
    const std::vector<double>& coeffs_Bz,
    const config_t<double>& conf)
{
    const size_t Nx = conf.Nx;
    const double dt = conf.dt;
    const double Lx = conf.Lx;
    const double weight_v = conf.q * conf.du * conf.dv;
    const double two_pi_over_Lx = 2.0 * M_PI / Lx;

    jx_hat_re.assign(Nx, 0.0);
    jx_hat_im.assign(Nx, 0.0);
    jy_hat_re.assign(Nx, 0.0);
    jy_hat_im.assign(Nx, 0.0);

    fftw_complex* buf = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * Nx);
    if (!buf) {
        throw std::runtime_error("FFTW allocation failed.");
    }

    fftw_plan plan_fwd = fftw_plan_dft_1d(
        static_cast<int>(Nx), buf, buf, FFTW_FORWARD, FFTW_MEASURE
    );
    if (!plan_fwd) {
        fftw_free(buf);
        throw std::runtime_error("FFTW plan creation failed.");
    }

    const double eps = 1e-14;

    for (size_t iu = 0; iu < conf.Nu; ++iu) {
        const double u = conf.u_min + (iu + 0.5) * conf.du;

        for (size_t iv = 0; iv < conf.Nv; ++iv) {
            const double v = conf.v_min + (iv + 0.5) * conf.dv;

            #pragma omp parallel for
            for (size_t ix = 0; ix < Nx; ++ix) {
                const double xpos = conf.x_min + ix * conf.dx;

                const double f = eval_f_nufi_ham_lie_Hf_HB_HE_1x2v<double, order>(
                    n_state, xpos, u, v,
                    coeffs_Ex, coeffs_Ey, coeffs_Bz, conf
                );

                buf[ix][0] = f;
                buf[ix][1] = 0.0;
            }

            fftw_execute(plan_fwd);

            for (size_t m = 0; m < Nx; ++m) {
                const int kmode = fourier_mode_1d(m, Nx);
                const double k = two_pi_over_Lx * static_cast<double>(kmode);
                const double ku = k * u;
                const double phase = ku * dt;

                const double a = buf[m][0];
                const double b = buf[m][1];

                // ----------------------------
                // j_x kernel
                // Kx = (1 - exp(-i ku dt)) / (i k)
                // ----------------------------
                double Kx_re, Kx_im;

                if (std::abs(k) < eps) {
                    Kx_re = u * dt;
                    Kx_im = 0.0;
                } else {
                    Kx_re = std::sin(phase) / k;
                    Kx_im = -(1.0 - std::cos(phase)) / k;
                }

                // ----------------------------
                // j_y kernel
                // Ky = v * (1 - exp(-i ku dt)) / (i ku)
                // ----------------------------
                double Ky_re, Ky_im;

                if (std::abs(ku) < eps) {
                    Ky_re = v * dt;
                    Ky_im = 0.0;
                } else {
                    Ky_re = v * std::sin(phase) / ku;
                    Ky_im = -v * (1.0 - std::cos(phase)) / ku;
                }

                // jx contribution
                {
                    const double real_part = a * Kx_re - b * Kx_im;
                    const double imag_part = a * Kx_im + b * Kx_re;

                    jx_hat_re[m] += weight_v * real_part;
                    jx_hat_im[m] += weight_v * imag_part;
                }

                // jy contribution
                {
                    const double real_part = a * Ky_re - b * Ky_im;
                    const double imag_part = a * Ky_im + b * Ky_re;

                    jy_hat_re[m] += weight_v * real_part;
                    jy_hat_im[m] += weight_v * imag_part;
                }
            }
        }
    }

    fftw_destroy_plan(plan_fwd);
    fftw_free(buf);
}

namespace strang_2nd_order
{

template <typename real, size_t order>
real eval_f_nufi_ham_strang_HE_HB_Hf_HB_HE_1x2v(
    size_t n, real x, real u, real v,
    const std::vector<real>& coeffs_Ex,
    const std::vector<real>& coeffs_Ey,
    const std::vector<real>& coeffs_Bz,
    const config_t<real>& conf)
{
    const size_t dim = 1;
    const size_t Nx_ext = conf.Nx + order - 1;
    const size_t stride_t = Nx_ext;

    real q_over_m = conf.q / conf.m;

    for (; n > 0; --n) {

        // 1) Undo final H_E(dt/2)
        {
            const real Ex = eval<real, order>(x, &coeffs_Ex[n * stride_t], conf);
            const real Ey = eval<real, order>(x, &coeffs_Ey[n * stride_t], conf);

            u -= real(0.5) * conf.dt * q_over_m * Ex;
            v -= real(0.5) * conf.dt * q_over_m * Ey;
        }

        // 2) Undo second H_B(dt/2)
        {
            const real Bz     = eval<real, order>(x, &coeffs_Bz[(n - 1) * stride_t], conf);
            const real dEy_dx = eval<real, order, 1>(x, &coeffs_Ey[n * stride_t], conf);
            const real Bz_star = Bz - real(0.5) * conf.dt * dEy_dx;

            const real theta = -real(0.5) * conf.dt * q_over_m * Bz_star;

            if (std::abs(theta) > real(1e-12)) {
                const real u_old = u;
                const real v_old = v;

                const real abs_theta = std::abs(theta);
                const real alpha = std::sin(abs_theta) / abs_theta;
                const real beta  = (real(1) - std::cos(abs_theta)) / (abs_theta * abs_theta);

                u = u_old + alpha * v_old * theta - beta * theta * theta * u_old;
                v = v_old - alpha * u_old * theta - beta * theta * theta * v_old;
            }
        }

        // 3) Undo H_f
        x -= conf.dt * u;

        // 4) Undo first H_B(dt/2)
        {
            const real Bz     = eval<real, order>(x, &coeffs_Bz[(n - 1) * stride_t], conf);
            const real dEy_dx = eval<real, order, 1>(x, &coeffs_Ey[n * stride_t], conf); // Is this possibly the wrong time and should be (n-1)?
            const real Bz_star = Bz - real(0.5) * conf.dt * dEy_dx;

            const real theta = -real(0.5) * conf.dt * q_over_m * Bz_star;

            if (std::abs(theta) > real(1e-12)) {
                const real u_old = u;
                const real v_old = v;

                const real abs_theta = std::abs(theta);
                const real alpha = std::sin(abs_theta) / abs_theta;
                const real beta  = (real(1) - std::cos(abs_theta)) / (abs_theta * abs_theta);

                u = u_old + alpha * v_old * theta - beta * theta * theta * u_old;
                v = v_old - alpha * u_old * theta - beta * theta * theta * v_old;
            }
        }

        // 5) Undo first H_E(dt/2)
        {
            const real Ex = eval<real, order>(x, &coeffs_Ex[n * stride_t], conf); // Is this possibly the wrong time and should be (n-1)?
            const real Ey = eval<real, order>(x, &coeffs_Ey[n * stride_t], conf); // Is this possibly the wrong time and should be (n-1)?

            u -= real(0.5) * conf.dt * q_over_m * Ex;
            v -= real(0.5) * conf.dt * q_over_m * Ey;
        }
    }

    return conf.f0_1x2v(x, u, v);
}


template <typename real, size_t order>
real eval_f_tilde_strang_1x2v(
    size_t n, real x, real u, real v,
    const std::vector<real>& coeffs_Ex,
    const std::vector<real>& coeffs_Ey,
    const std::vector<real>& coeffs_Bz,
    const config_t<real>& conf)
{
    // Convention:
    //   eval_f_tilde_strang_1x2v(n, ...) returns the partially advanced state
    //   entering the H_f-step of the nth full update, i.e.
    //
    //     \tilde f^{n-1} = Phi_HE(dt/2) Phi_HB(dt/2) f^{n-1}
    //
    // Hence this routine is valid only for n >= 1 and uses fields at level n-1.

    if (n == 0) {
        throw std::invalid_argument(
            "eval_f_tilde_strang_1x2v: n must be >= 1 under the convention that j_n uses fields from time level n-1."
        );
    }

    const size_t Nx_ext = conf.Nx + order - 1;
    const size_t stride_t = Nx_ext;

    real q_over_m = conf.q / conf.m;

    // 1) Undo H_B(dt/2) using fields at level n-1
    {
        const real Bz     = eval<real, order>(x, &coeffs_Bz[(n - 1) * stride_t], conf);
        const real dEy_dx = eval<real, order, 1>(x, &coeffs_Ey[(n - 1) * stride_t], conf);
        const real Bz_star = Bz - real(0.5) * conf.dt * dEy_dx;

        const real theta = -real(0.5) * conf.dt * q_over_m * Bz_star;

        if (std::abs(theta) > real(1e-12)) {
            const real u_old = u;
            const real v_old = v;

            const real abs_theta = std::abs(theta);
            const real alpha = std::sin(abs_theta) / abs_theta;
            const real beta  = (real(1) - std::cos(abs_theta)) / (abs_theta * abs_theta);

            u = u_old + alpha * v_old * theta - beta * theta * theta * u_old;
            v = v_old - alpha * u_old * theta - beta * theta * theta * v_old;
        }
    }

    // 2) Undo H_E(dt/2) using fields at level n-1
    {
        const real Ex = eval<real, order>(x, &coeffs_Ex[(n - 1) * stride_t], conf);
        const real Ey = eval<real, order>(x, &coeffs_Ey[(n - 1) * stride_t], conf);

        u -= real(0.5) * conf.dt * q_over_m * Ex;
        v -= real(0.5) * conf.dt * q_over_m * Ey;
    }

    // 3) Evaluate f^{n-1} at the resulting footpoint
    return eval_f_nufi_ham_strang_HE_HB_Hf_HB_HE_1x2v<real, order>(
        n - 1, x, u, v,
        coeffs_Ex, coeffs_Ey, coeffs_Bz,
        conf
    );
}


template <size_t order>
void eval_j_time_integral_Hf_exact_1x2v_fourier(
    size_t n_state,
    std::vector<double>& jx_hat_re,
    std::vector<double>& jx_hat_im,
    std::vector<double>& jy_hat_re,
    std::vector<double>& jy_hat_im,
    const std::vector<double>& coeffs_Ex,
    const std::vector<double>& coeffs_Ey,
    const std::vector<double>& coeffs_Bz,
    const config_t<double>& conf)
{
    const size_t Nx = conf.Nx;
    const double dt = conf.dt;
    const double Lx = conf.Lx;
    const double weight_v = conf.q * conf.du * conf.dv;
    const double two_pi_over_Lx = 2.0 * M_PI / Lx;

    jx_hat_re.assign(Nx, 0.0);
    jx_hat_im.assign(Nx, 0.0);
    jy_hat_re.assign(Nx, 0.0);
    jy_hat_im.assign(Nx, 0.0);

    fftw_complex* buf = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * Nx);
    if (!buf) {
        throw std::runtime_error("FFTW allocation failed.");
    }

    fftw_plan plan_fwd = fftw_plan_dft_1d(
        static_cast<int>(Nx), buf, buf, FFTW_FORWARD, FFTW_MEASURE
    );
    if (!plan_fwd) {
        fftw_free(buf);
        throw std::runtime_error("FFTW plan creation failed.");
    }

    const double eps = 1e-14;

    for (size_t iu = 0; iu < conf.Nu; ++iu) {
        const double u = conf.u_min + (iu + 0.5) * conf.du;

        for (size_t iv = 0; iv < conf.Nv; ++iv) {
            const double v = conf.v_min + (iv + 0.5) * conf.dv;

            #pragma omp parallel for
            for (size_t ix = 0; ix < Nx; ++ix) {
                const double xpos = conf.x_min + ix * conf.dx;

                const double f_tilde = eval_f_tilde_strang_1x2v<double, order>(
                            n_state, xpos, u, v,
                            coeffs_Ex, coeffs_Ey, coeffs_Bz,
                            conf
                        );

                buf[ix][0] = f_tilde;
                buf[ix][1] = 0.0;
            }

            fftw_execute(plan_fwd);

            for (size_t m = 0; m < Nx; ++m) {
                const int kmode = fourier_mode_1d(m, Nx);
                const double k = two_pi_over_Lx * static_cast<double>(kmode);
                const double ku = k * u;
                const double phase = ku * dt;

                const double a = buf[m][0];
                const double b = buf[m][1];

                // j_x kernel:
                // integral_0^dt u exp(-i k u s) ds
                // = (1 - exp(-i k u dt)) / (i k),  k != 0
                double Kx_re, Kx_im;
                if (std::abs(k) < eps) {
                    Kx_re = u * dt;
                    Kx_im = 0.0;
                } else {
                    Kx_re = std::sin(phase) / k;
                    Kx_im = -(1.0 - std::cos(phase)) / k;
                }

                // j_y kernel:
                // integral_0^dt v exp(-i k u s) ds
                // = v (1 - exp(-i k u dt)) / (i k u),  ku != 0
                double Ky_re, Ky_im;
                if (std::abs(ku) < eps) {
                    Ky_re = v * dt;
                    Ky_im = 0.0;
                } else {
                    Ky_re = v * std::sin(phase) / ku;
                    Ky_im = -v * (1.0 - std::cos(phase)) / ku;
                }

                {
                    const double real_part = a * Kx_re - b * Kx_im;
                    const double imag_part = a * Kx_im + b * Kx_re;

                    jx_hat_re[m] += weight_v * real_part;
                    jx_hat_im[m] += weight_v * imag_part;
                }

                {
                    const double real_part = a * Ky_re - b * Ky_im;
                    const double imag_part = a * Ky_im + b * Ky_re;

                    jy_hat_re[m] += weight_v * real_part;
                    jy_hat_im[m] += weight_v * imag_part;
                }
            }
        }
    }

    fftw_destroy_plan(plan_fwd);
    fftw_free(buf);
}


template <typename real, size_t order>
void eval_rho_ham_strang_HE_HB_Hf_HB_HE_1x2v(
    size_t n,
    std::vector<real>& rho,
    const std::vector<real>& coeffs_Ex,
    const std::vector<real>& coeffs_Ey,
    const std::vector<real>& coeffs_Bz,
    const config_t<real>& conf)
{
    #pragma omp parallel for
    for (size_t l = 0; l < conf.Nx; ++l) {
        const real x = conf.x_min + l * conf.dx;

        real sum0 = real(0);

        for (size_t iu = 0; iu < conf.Nu; ++iu) {
            for (size_t iv = 0; iv < conf.Nv; ++iv) {
                const real u = conf.u_min + (iu + real(0.5)) * conf.du;
                const real v = conf.v_min + (iv + real(0.5)) * conf.dv;

                const real f = eval_f_nufi_ham_strang_HE_HB_Hf_HB_HE_1x2v<real, order>(
                    n, x, u, v,
                    coeffs_Ex, coeffs_Ey, coeffs_Bz, conf
                );

                sum0 += f;
            }
        }

        rho[l] = conf.q * sum0 * conf.du * conf.dv;
    }
}

} // namespace strang_2nd_order

}

namespace relativistic
{

template <typename real>
real gamma(real p, real m, real c)
{
    return std::sqrt(1 + p*p/(m*m*c*c));
}

template <typename real, size_t order>
real eval_ftilda(size_t n, real x, real p,
                 const real *coeffs, const config_t<real> &conf)
{
    if (n == 0) return conf.f0(x,p);

    const size_t stride_x = 1;
    const size_t stride_t = stride_x*(conf.Nx + order - 1);

    real Ex;
    const real *c;

    // We omit the initial half-step.

    while (--n)
    {
        x -= conf.dt*p/(conf.m*gamma(p,conf.m,conf.light_speed));

        c  = coeffs + n*stride_t;
        Ex = eval<real,order,1>(x,c,conf);

        p += conf.dt*conf.q*Ex;
    }

    // The final half-step.
    x -= conf.dt*p/(conf.m*gamma(p,conf.m,conf.light_speed));

    c  = coeffs + n*stride_t;
    Ex = eval<real,order,1>(x,c,conf);

    p += 0.5*conf.dt*conf.q*Ex;

    return conf.f0(x,p);
}

template <typename real, size_t order>
real eval_f(size_t n, real x, real p, 
            const real *coeffs, const config_t<real> &conf)
{
    if (n == 0) return conf.f0(x,p);

    const size_t stride_x = 1;
    const size_t stride_t = stride_x*(conf.Nx + order - 1);

    real Ex;
    const real *c;

    // Initial half-step.
    c  = coeffs + n*stride_t;
    Ex = conf.q*eval<real,order,1>(x,c,conf);  // Careful: eval uses phi, for which we have E(x) = -d/dx phi(x)
    p += 0.5*conf.dt*Ex;

    while (--n)
    {
        x -= conf.dt*p/(conf.m*gamma(p,conf.m,conf.light_speed));
        c  = coeffs + n*stride_t;
        Ex = conf.q*eval<real,order,1>(x,c,conf);
        p += conf.dt*Ex;
    }

    // Final half-step.
    x -= conf.dt*p/(conf.m*gamma(p,conf.m,conf.light_speed));
    c  = coeffs + n*stride_t;
    Ex = conf.q*eval<real,order,1>(x,c,conf);
    p += 0.5*conf.dt*Ex;

    return conf.f0(x,p);
}

template <typename real, size_t order>
void eval_char_map(size_t n, real& x, real& p, 
                   const real *coeffs, const config_t<real> &conf)
{
    if (n > 0) {
        const size_t stride_x = 1;
        const size_t stride_t = stride_x*(conf.Nx + order - 1);

        real Ex;
        const real *c;

        // Initial half-step.
        c  = coeffs + n*stride_t;
        Ex = conf.q*eval<real,order,1>(x,c,conf);
        p += 0.5*conf.dt*Ex;

        while (--n)
        {
            x -= conf.dt*p/(conf.m*gamma(p,conf.m,conf.light_speed));
            c  = coeffs + n*stride_t;
            Ex = conf.q*eval<real,order,1>(x,c,conf);
            p += conf.dt*Ex;
        }

        // Final half-step.
        x -= conf.dt*p/(conf.m*gamma(p,conf.m,conf.light_speed));
        c  = coeffs + n*stride_t;
        Ex = conf.q*eval<real,order,1>(x,c,conf);
        p += 0.5*conf.dt*Ex;
    }
}


template <typename real, size_t order>
real eval_rho( size_t n, real x, const real *coeffs, const config_t<real> &conf )
{
    const real dp = (conf.u_max-conf.u_min) / conf.Nu;
    const real p_min = conf.u_min + 0.5*dp;

    real rho = 0;
    for ( size_t ii = 0; ii < conf.Nu; ++ii ){
        rho += eval_ftilda<real,order>( n, x, p_min + ii*dp, coeffs, conf );
    }

    return dp*rho;
}

template <typename real, size_t order>
real eval_rho_on_grid( size_t n, size_t i, const real *coeffs, const config_t<real> &conf )
{
    return eval_rho<real,order>(n,conf.x_min + i*conf.dx,coeffs,conf);
}


}

}
}


namespace dim2
{


template <typename real, size_t order>
real eval_ftilda( size_t n, real x, real y, real u, real v,
                  const real *coeffs, const config_t<real> &conf )
{
    if ( n == 0 ) return conf.f0(x,y,u,v);

    const size_t stride_x = 1;
    const size_t stride_y = stride_x*(conf.Nx + order - 1);
    const size_t stride_t = stride_y*(conf.Ny + order - 1);

    real Ex, Ey;
    const real *c;

    // We omit the initial half-step.

    while ( --n )
    {
        x -= conf.dt*u;
        y -= conf.dt*v;

        c  = coeffs + n*stride_t;
        Ex = -eval<real,order,1,0>( x, y, c, conf );
        Ey = -eval<real,order,0,1>( x, y, c, conf );

        u += conf.dt*Ex;
        v += conf.dt*Ey;
    }

    // The final half-step.
    x -= conf.dt*u;
    y -= conf.dt*v;

    c  = coeffs + n*stride_t;
    Ex = -eval<real,order,1,0>( x, y, c, conf );
    Ey = -eval<real,order,0,1>( x, y, c, conf );

    u += 0.5*conf.dt*Ex;
    v += 0.5*conf.dt*Ey;

    return conf.f0(x,y,u,v);
}

template <typename real, size_t order>
real eval_f( size_t n, real x, real y, real u, real v,
             const real *coeffs, const config_t<real> &conf )
{
    if ( n == 0 ) return conf.f0(x,y,u,v);

    const size_t stride_x = 1;
    const size_t stride_y = stride_x*(conf.Nx + order - 1);
    const size_t stride_t = stride_y*(conf.Ny + order - 1);

    real Ex, Ey;
    const real *c;

    // Initial half-step.
    c  = coeffs + n*stride_t;
    Ex = -eval<real,order,1,0>( x, y, c, conf );
    Ey = -eval<real,order,0,1>( x, y, c, conf );

    u += 0.5*conf.dt*Ex;
    v += 0.5*conf.dt*Ey;

    while ( --n )
    {
        x -= conf.dt*u;
        y -= conf.dt*v;

        c  = coeffs + n*stride_t;
        Ex = -eval<real,order,1,0>( x, y, c, conf );
        Ey = -eval<real,order,0,1>( x, y, c, conf );

        u += conf.dt*Ex;
        v += conf.dt*Ey;
    }

    // Final half-step.
    x -= conf.dt*u;
    y -= conf.dt*v;

    c  = coeffs + n*stride_t;
    Ex = -eval<real,order,1,0>( x, y, c, conf );
    Ey = -eval<real,order,0,1>( x, y, c, conf );

    u += 0.5*conf.dt*Ex;
    v += 0.5*conf.dt*Ey;

    return conf.f0(x,y,u,v);
}

template <typename real, size_t order>
real eval_f_on_grid( size_t n, size_t index_x, size_t index_y, size_t index_u, size_t index_v,
             const real *coeffs, const config_t<real> &conf )
{
	real x = conf.x_min + index_x*conf.dx;
	real y = conf.y_min + index_y*conf.dy;
	real u = conf.u_min + index_u*conf.du;
	real v = conf.v_min + index_v*conf.dv;

    if ( n == 0 ) return conf.f0(x,y,u,v);

    const size_t stride_x = 1;
    const size_t stride_y = stride_x*(conf.Nx + order - 1);
    const size_t stride_t = stride_y*(conf.Ny + order - 1);

    real Ex, Ey;
    const real *c;

    // Initial half-step.
    c  = coeffs + n*stride_t;
    Ex = -eval<real,order,1,0>( x, y, c, conf );
    Ey = -eval<real,order,0,1>( x, y, c, conf );

    u += 0.5*conf.dt*Ex;
    v += 0.5*conf.dt*Ey;

    while ( --n )
    {
        x -= conf.dt*u;
        y -= conf.dt*v;

        c  = coeffs + n*stride_t;
        Ex = -eval<real,order,1,0>( x, y, c, conf );
        Ey = -eval<real,order,0,1>( x, y, c, conf );

        u += conf.dt*Ex;
        v += conf.dt*Ey;
    }

    // Final half-step.
    x -= conf.dt*u;
    y -= conf.dt*v;

    c  = coeffs + n*stride_t;
    Ex = -eval<real,order,1,0>( x, y, c, conf );
    Ey = -eval<real,order,0,1>( x, y, c, conf );

    u += 0.5*conf.dt*Ex;
    v += 0.5*conf.dt*Ey;

    return conf.f0(x,y,u,v);
}

template <typename real, size_t order>
real eval_rho( size_t n, size_t l, const real *coeffs, const config_t<real> &conf )
{
    const size_t i = l % conf.Nx;
    const size_t j = l / conf.Nx;

    const real   x = conf.x_min + i*conf.dx; 
    const real   y = conf.y_min + j*conf.dy; 

    const real du = (conf.u_max - conf.u_min) / conf.Nu;
    const real dv = (conf.v_max - conf.v_min) / conf.Nv;

    const real u_min = conf.u_min + 0.5*du;
    const real v_min = conf.v_min + 0.5*dv;

    real rho = 0;
    for ( size_t jj = 0; jj < conf.Nv; ++jj )
    for ( size_t ii = 0; ii < conf.Nu; ++ii )
    {
        real u = u_min + ii*du;
        real v = v_min + jj*dv;

        rho += eval_ftilda<real,order>( n, x, y, u, v, coeffs, conf );
    }
    rho = 1 - du*dv*rho;

    return rho;
}

namespace redux_2x3v
{

template <typename real, size_t order>
void eval_char_map_nufi_ham_lie_Hf_HB_HE_2x3v(size_t n, real& x, real& y, real& u, real& v, real& w,
    const std::vector<real>& coeffs_Ex, const std::vector<real>& coeffs_Ey, const std::vector<real>& coeffs_Ez, 
    const std::vector<real>& coeffs_Bx, const std::vector<real>& coeffs_By, const std::vector<real>& coeffs_Bz, 
    const config_t<real>& conf)
{
    const size_t dim = 2;
    const size_t stride_x = 1;
    const size_t stride_y = stride_x*(conf.Nx + order - 1);
    const size_t stride_t = stride_y*(conf.Ny + order - 1);

    real q_over_m = conf.q / conf.m;

    for (; n > 0; n--) {

        real Ex = eval<real, order>(x,y,&coeffs_Ex[(n)*stride_t],conf);
        real Ey = eval<real, order>(x,y,&coeffs_Ey[(n)*stride_t],conf);
        real Ez = eval<real, order>(x,y,&coeffs_Ez[(n)*stride_t],conf);
        real Bx = eval<real, order>(x,y,&coeffs_Bx[(n-1)*stride_t],conf);
        real By = eval<real, order>(x,y,&coeffs_By[(n-1)*stride_t],conf);
        real Bz = eval<real, order>(x,y,&coeffs_Bz[(n-1)*stride_t],conf);


        u -= conf.dt * q_over_m * Ex;
        v -= conf.dt * q_over_m * Ey;
        w -= conf.dt * q_over_m * Ez;

        // exact rotation
        // scale with timestep and charge
        real theta_x = conf.dt * q_over_m * Bx;
        real theta_y = conf.dt * q_over_m * By;
        real theta_z = conf.dt * q_over_m * Bz;

        // magnitude
        real theta = std::sqrt(theta_x*theta_x + theta_y*theta_y + theta_z*theta_z);

        if (theta > 1e-12) {
            // normalized rotation axis
            real bx = theta_x / theta;
            real by = theta_y / theta;
            real bz = theta_z / theta;

            // trig coefficients
            real s = std::sin(theta);
            real c = std::cos(theta);

            // original velocity
            real u_old = u;
            real v_old = v;
            real w_old = w;

            // cross product b × v
            real cx = by * w_old - bz * v_old;
            real cy = bz * u_old - bx * w_old;
            real cz = bx * v_old - by * u_old;

            // double cross b × (b × v)
            real dx = by * cz - bz * cy;
            real dy = bz * cx - bx * cz;
            real dz = bx * cy - by * cx;

            // Rodrigues update
            u = u_old + s * cx + (1 - c) * dx;
            v = v_old + s * cy + (1 - c) * dy;
            w = w_old + s * cz + (1 - c) * dz;
        }

        // Update x.
        x -= conf.dt * u;
        y -= conf.dt * v;
    }


}

template <typename real, size_t order>
real eval_f_nufi_cmm_ham_lie_Hf_HB_HE_2x3v(size_t n, real x, real y, real u, real v, real w,
    const std::vector<real>& coeffs_Ex, const std::vector<real>& coeffs_Ey, const std::vector<real>& coeffs_Ez,
    const std::vector<real>& coeffs_Bx, const std::vector<real>& coeffs_By, const std::vector<real>& coeffs_Bz,
    const config_t<real>& conf)
{
    eval_char_map_nufi_ham_lie_Hf_HB_HE_2x3v<real,order>(n,x,y,u,v,w,
        coeffs_Ex,coeffs_Ey,coeffs_Ez,coeffs_Bx,coeffs_By,coeffs_Bz,conf);
    return conf.f0_2x3v(x,y,u,v,w);
}

template <typename real, size_t order>
real eval_f_nufi_ham_lie_Hf_HB_HE_2x3v(size_t n, real x, real y, real u, real v, real w,
    const std::vector<real>& coeffs_Ex, const std::vector<real>& coeffs_Ey, const std::vector<real>& coeffs_Ez, 
    const std::vector<real>& coeffs_Bx, const std::vector<real>& coeffs_By, const std::vector<real>& coeffs_Bz, 
    const config_t<real>& conf)
{
    const size_t dim = 2;
    const size_t stride_x = 1;
    const size_t stride_y = stride_x*(conf.Nx + order - 1);
    const size_t stride_t = stride_y*(conf.Ny + order - 1);

    real q_over_m = conf.q / conf.m;

    for (; n > 0; n--) {

        real Ex = eval<real, order>(x,y,&coeffs_Ex[(n)*stride_t],conf);
        real Ey = eval<real, order>(x,y,&coeffs_Ey[(n)*stride_t],conf);
        real Ez = eval<real, order>(x,y,&coeffs_Ez[(n)*stride_t],conf);
        real Bx = eval<real, order>(x,y,&coeffs_Bx[(n-1)*stride_t],conf);
        real By = eval<real, order>(x,y,&coeffs_By[(n-1)*stride_t],conf);
        real Bz = eval<real, order>(x,y,&coeffs_Bz[(n-1)*stride_t],conf);


        u -= conf.dt * q_over_m * Ex;
        v -= conf.dt * q_over_m * Ey;
        w -= conf.dt * q_over_m * Ez;

        // exact rotation
        // scale with timestep and charge
        /* real theta_x = -conf.dt * q_over_m * Bx;
        real theta_y = -conf.dt * q_over_m * By;
        real theta_z = -conf.dt * q_over_m * Bz; */
        real theta_x = conf.dt * q_over_m * Bx;
        real theta_y = conf.dt * q_over_m * By;
        real theta_z = conf.dt * q_over_m * Bz;

        // magnitude
        real theta = std::sqrt(theta_x*theta_x + theta_y*theta_y + theta_z*theta_z);

        if (theta > 1e-12) {
            // normalized rotation axis
            real bx = theta_x / theta;
            real by = theta_y / theta;
            real bz = theta_z / theta;

            // trig coefficients
            real s = std::sin(theta);
            real c = std::cos(theta);

            // original velocity
            real u_old = u;
            real v_old = v;
            real w_old = w;

            // cross product b × v
            real cx = by * w_old - bz * v_old;
            real cy = bz * u_old - bx * w_old;
            real cz = bx * v_old - by * u_old;

            // double cross b × (b × v)
            real dx = by * cz - bz * cy;
            real dy = bz * cx - bx * cz;
            real dz = bx * cy - by * cx;

            // Rodrigues update
            u = u_old + s * cx + (1 - c) * dx;
            v = v_old + s * cy + (1 - c) * dy;
            w = w_old + s * cz + (1 - c) * dz;
        }

        // Update x.
        x -= conf.dt * u;
        y -= conf.dt * v;
    }

    return conf.f0_2x3v(x, y, u, v, w);
}

template <typename real, size_t order>
void eval_rho_ham_lie_Hf_HB_HE_2x3v(size_t n, std::vector<real>& rho, 
    const std::vector<real>& coeffs_Ex, const std::vector<real>& coeffs_Ey,
    const std::vector<real>& coeffs_Ez, const std::vector<real>& coeffs_Bx,
    const std::vector<real>& coeffs_By, const std::vector<real>& coeffs_Bz, 
    const config_t<real> &conf )
{
    #pragma omp parallel for
    for(size_t l = 0; l < conf.Nx*conf.Ny; l++){
        size_t ix = l % conf.Nx;
        size_t iy = l / conf.Nx;

        real x = conf.x_min + ix*conf.dx; 
        real y = conf.y_min + iy*conf.dy; 

        real sum0 = 0;
        #pragma omp parallel for collapse(3) reduction(+:sum0)
        for(size_t iu = 0; iu < conf.Nu; iu++)
        for(size_t iv = 0; iv < conf.Nv; iv++)
        for(size_t iw = 0; iw < conf.Nw; iw++){
            real u = conf.u_min + (iu + 0.5) * conf.du;
            real v = conf.v_min + (iv + 0.5) * conf.dv;
            real w = conf.w_min + (iw + 0.5) * conf.dw;

            real f = eval_f_nufi_ham_lie_Hf_HB_HE_2x3v<real,order>(n, x, y, u, v, w, 
                            coeffs_Ex, coeffs_Ey, coeffs_Ez, coeffs_Bx, coeffs_By, coeffs_Bz, conf );

            sum0 += f;
        }
        
        rho[l] = conf.q * sum0 * conf.du * conf.dv * conf.dw;
    }
}

template <typename real, size_t order>
void eval_rho_ham_lie_Hf_HB_HE_2x3v_mpi(
    size_t n,
    std::vector<real>& rho,
    const std::vector<real>& coeffs_Ex,
    const std::vector<real>& coeffs_Ey,
    const std::vector<real>& coeffs_Ez,
    const std::vector<real>& coeffs_Bx,
    const std::vector<real>& coeffs_By,
    const std::vector<real>& coeffs_Bz,
    const config_t<real>& conf)
{
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const size_t Ncells = conf.Nx * conf.Ny;

    const size_t chunk_size = Ncells / static_cast<size_t>(size);
    const size_t remainder  = Ncells % static_cast<size_t>(size);

    const size_t start_idx =
        static_cast<size_t>(rank) * chunk_size
        + std::min(static_cast<size_t>(rank), remainder);

    const size_t end_idx =
        start_idx
        + chunk_size
        + (static_cast<size_t>(rank) < remainder ? 1 : 0);

    const size_t local_N = end_idx - start_idx;

    std::vector<real> rho_local(local_N, real(0));

    #pragma omp parallel for
    for (size_t k = 0; k < local_N; ++k) {
        const size_t l = start_idx + k;

        const size_t ix = l % conf.Nx;
        const size_t iy = l / conf.Nx;

        const real x = conf.x_min + static_cast<real>(ix) * conf.dx;
        const real y = conf.y_min + static_cast<real>(iy) * conf.dy;

        real sum0 = real(0);

        #pragma omp parallel for collapse(3) reduction(+:sum0)
        for (size_t iu = 0; iu < conf.Nu; ++iu) {
            for (size_t iv = 0; iv < conf.Nv; ++iv) {
                for (size_t iw = 0; iw < conf.Nw; ++iw) {
                    const real u = conf.u_min + (static_cast<real>(iu) + real(0.5)) * conf.du;
                    const real v = conf.v_min + (static_cast<real>(iv) + real(0.5)) * conf.dv;
                    const real w = conf.w_min + (static_cast<real>(iw) + real(0.5)) * conf.dw;

                    const real f =
                        eval_f_nufi_ham_lie_Hf_HB_HE_2x3v<real, order>(
                            n,x,y,u,v,w,
                            coeffs_Ex,coeffs_Ey,coeffs_Ez,
                            coeffs_Bx,coeffs_By,coeffs_Bz,
                            conf
                        );

                    sum0 += f;
                }
            }
        }

        rho_local[k] = conf.q * sum0 * conf.du * conf.dv * conf.dw;
    }

    rho.assign(Ncells, real(0));

    std::vector<int> recvcounts(size);
    std::vector<int> displs(size);

    for (int r = 0; r < size; ++r) {
        const size_t r_start =
            static_cast<size_t>(r) * chunk_size
            + std::min(static_cast<size_t>(r), remainder);

        const size_t r_N =
            chunk_size
            + (static_cast<size_t>(r) < remainder ? 1 : 0);

        recvcounts[r] = static_cast<int>(r_N);
        displs[r]     = static_cast<int>(r_start);
    }
    
    // rho only in rank 0.
    /* MPI_Gatherv( 
        rho_local.data(),
        static_cast<int>(local_N),
        MPI_DOUBLE,
        rho.data(),
        recvcounts.data(),
        displs.data(),
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    ); */

    // rho at all ranks afterwards.
    MPI_Allgatherv(
    rho_local.data(),
    static_cast<int>(local_N),
    MPI_DOUBLE,
    rho.data(),
    recvcounts.data(),
    displs.data(),
    MPI_DOUBLE,
    MPI_COMM_WORLD
    );
}

// Velocity-decomposed density: each quadrature point belongs to one shell.
template<size_t order>
void eval_rho_ham_lie_Hf_HB_HE_2x3v_velocity_mpi(size_t n, std::vector<double>& rho,
    const std::vector<double>& cEx, const std::vector<double>& cEy, const std::vector<double>& cEz,
    const std::vector<double>& cBx, const std::vector<double>& cBy, const std::vector<double>& cBz,
    const config_t<double>& conf, const std::vector<size_t>& indices)
{
    rho.assign(conf.Nx*conf.Ny,0);
    #pragma omp parallel for
    for (size_t l=0; l<rho.size(); ++l) {
        const double x=conf.x_min+(l%conf.Nx)*conf.dx, y=conf.y_min+(l/conf.Nx)*conf.dy;
        double sum=0;
        for (size_t a:indices) {
            const double u=conf.u_min+(a/(conf.Nv*conf.Nw)+.5)*conf.du;
            const double v=conf.v_min+((a/conf.Nw)%conf.Nv+.5)*conf.dv;
            const double w=conf.w_min+(a%conf.Nw+.5)*conf.dw;
            sum+=eval_f_nufi_ham_lie_Hf_HB_HE_2x3v<double,order>(n,x,y,u,v,w,cEx,cEy,cEz,cBx,cBy,cBz,conf);
        }
        rho[l]=conf.q*conf.du*conf.dv*conf.dw*sum;
    }
    MPI_Allreduce(MPI_IN_PLACE,rho.data(),static_cast<int>(rho.size()),MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
}

inline int fourier_mode_1d(size_t m, size_t N)
{
    if (m <= N / 2) return static_cast<int>(m);
    return static_cast<int>(m) - static_cast<int>(N);
}

template <size_t order>
void eval_j_time_integral_Hf_exact_2x3v_fourier(
    size_t n_state,
    std::vector<double>& jx_hat_re,
    std::vector<double>& jx_hat_im,
    std::vector<double>& jy_hat_re,
    std::vector<double>& jy_hat_im,
    std::vector<double>& jz_hat_re,
    std::vector<double>& jz_hat_im,
    const std::vector<double>& coeffs_Ex,
    const std::vector<double>& coeffs_Ey,
    const std::vector<double>& coeffs_Ez,
    const std::vector<double>& coeffs_Bx,
    const std::vector<double>& coeffs_By,
    const std::vector<double>& coeffs_Bz,
    const config_t<double>& conf)
{
    const size_t Nx = conf.Nx;
    const size_t Ny = conf.Ny;
    const size_t Nxy = Nx * Ny;

    const double dt = conf.dt;
    const double Lx = conf.Lx;
    const double Ly = conf.Ly;

    const double weight_v = conf.q * conf.du * conf.dv * conf.dw;
    const double two_pi_over_Lx = 2.0 * M_PI / Lx;
    const double two_pi_over_Ly = 2.0 * M_PI / Ly;

    jx_hat_re.assign(Nxy, 0.0);
    jx_hat_im.assign(Nxy, 0.0);
    jy_hat_re.assign(Nxy, 0.0);
    jy_hat_im.assign(Nxy, 0.0);
    jz_hat_re.assign(Nxy, 0.0);
    jz_hat_im.assign(Nxy, 0.0);

    fftw_complex* buf =
        (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * Nxy);
    if (!buf) {
        throw std::runtime_error("FFTW allocation failed.");
    }

    fftw_plan plan_fwd = fftw_plan_dft_2d(
        static_cast<int>(Ny), static_cast<int>(Nx),
        buf, buf, FFTW_FORWARD, FFTW_MEASURE
    );
    if (!plan_fwd) {
        fftw_free(buf);
        throw std::runtime_error("FFTW plan creation failed.");
    }

    const double eps = 1e-14;

    for (size_t iu = 0; iu < conf.Nu; ++iu) {
        const double u = conf.u_min + (iu + 0.5) * conf.du;

        for (size_t iv = 0; iv < conf.Nv; ++iv) {
            const double v = conf.v_min + (iv + 0.5) * conf.dv;

            for (size_t iw = 0; iw < conf.Nw; ++iw) {
                const double w = conf.w_min + (iw + 0.5) * conf.dw;

                #pragma omp parallel for collapse(2)
                for (size_t iy = 0; iy < Ny; ++iy) {
                    for (size_t ix = 0; ix < Nx; ++ix) {
                        const double xpos = conf.x_min + ix * conf.dx;
                        const double ypos = conf.y_min + iy * conf.dy;

                        const double f =
                            eval_f_nufi_ham_lie_Hf_HB_HE_2x3v<double, order>(
                                n_state, xpos, ypos, u, v, w,
                                coeffs_Ex, coeffs_Ey, coeffs_Ez,
                                coeffs_Bx, coeffs_By, coeffs_Bz,
                                conf
                            );

                        const size_t idx = iy * Nx + ix;
                        buf[idx][0] = f;
                        buf[idx][1] = 0.0;
                    }
                }

                fftw_execute(plan_fwd);

                for (size_t my = 0; my < Ny; ++my) {
                    const int ky_mode = fourier_mode_1d(my, Ny);
                    const double ky =
                        two_pi_over_Ly * static_cast<double>(ky_mode);

                    for (size_t mx = 0; mx < Nx; ++mx) {
                        const int kx_mode = fourier_mode_1d(mx, Nx);
                        const double kx =
                            two_pi_over_Lx * static_cast<double>(kx_mode);

                        const size_t m = my * Nx + mx;

                        // xi = v · k = u*kx + v*ky
                        const double xi = u * kx + v * ky;
                        const double phase = xi * dt;

                        const double a = buf[m][0];
                        const double b = buf[m][1];

                        // Common kernel:
                        // G = (1 - exp(-i xi dt)) / (i xi)
                        //   = sin(phase)/xi - i (1-cos(phase))/xi
                        double G_re, G_im;
                        if (std::abs(xi) < eps) {
                            G_re = dt;
                            G_im = 0.0;
                        } else {
                            G_re = std::sin(phase) / xi;
                            G_im = -(1.0 - std::cos(phase)) / xi;
                        }

                        auto accumulate_component =
                            [&](double vel_comp,
                                std::vector<double>& hat_re,
                                std::vector<double>& hat_im)
                        {
                            const double K_re = vel_comp * G_re;
                            const double K_im = vel_comp * G_im;

                            const double real_part = a * K_re - b * K_im;
                            const double imag_part = a * K_im + b * K_re;

                            hat_re[m] += weight_v * real_part;
                            hat_im[m] += weight_v * imag_part;
                        };

                        accumulate_component(u, jx_hat_re, jx_hat_im);
                        accumulate_component(v, jy_hat_re, jy_hat_im);
                        accumulate_component(w, jz_hat_re, jz_hat_im);
                    }
                }
            }
        }
    }

    fftw_destroy_plan(plan_fwd);
    fftw_free(buf);
}


template <size_t order>
void eval_j_time_integral_Hf_exact_2x3v_fourier_mpi(
    size_t n_state,
    std::vector<double>& jx_hat_re,
    std::vector<double>& jx_hat_im,
    std::vector<double>& jy_hat_re,
    std::vector<double>& jy_hat_im,
    std::vector<double>& jz_hat_re,
    std::vector<double>& jz_hat_im,
    const std::vector<double>& coeffs_Ex,
    const std::vector<double>& coeffs_Ey,
    const std::vector<double>& coeffs_Ez,
    const std::vector<double>& coeffs_Bx,
    const std::vector<double>& coeffs_By,
    const std::vector<double>& coeffs_Bz,
    const config_t<double>& conf,
    const std::vector<size_t>* velocity_indices = nullptr)
{
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const size_t Nx = conf.Nx;
    const size_t Ny = conf.Ny;
    const size_t Nxy = Nx * Ny;

    const double dt = conf.dt;
    const double Lx = conf.Lx;
    const double Ly = conf.Ly;

    const double weight_v = conf.q * conf.du * conf.dv * conf.dw;
    const double two_pi_over_Lx = 2.0 * M_PI / Lx;
    const double two_pi_over_Ly = 2.0 * M_PI / Ly;

    /*
        Packed local/global layout:

        component 0: jx_hat_re
        component 1: jx_hat_im
        component 2: jy_hat_re
        component 3: jy_hat_im
        component 4: jz_hat_re
        component 5: jz_hat_im
    */
    std::vector<double> j_hat_local(6 * Nxy, 0.0);
    std::vector<double> j_hat_global(6 * Nxy, 0.0);

    const size_t off_jx_re = 0 * Nxy;
    const size_t off_jx_im = 1 * Nxy;
    const size_t off_jy_re = 2 * Nxy;
    const size_t off_jy_im = 3 * Nxy;
    const size_t off_jz_re = 4 * Nxy;
    const size_t off_jz_im = 5 * Nxy;

    fftw_complex* buf =
        reinterpret_cast<fftw_complex*>(
            fftw_malloc(sizeof(fftw_complex) * Nxy)
        );

    if (!buf) {
        throw std::runtime_error("FFTW allocation failed.");
    }

    fftw_plan plan_fwd = fftw_plan_dft_2d(
        static_cast<int>(Ny),
        static_cast<int>(Nx),
        buf,
        buf,
        FFTW_FORWARD,
        FFTW_MEASURE
    );

    if (!plan_fwd) {
        fftw_free(buf);
        throw std::runtime_error("FFTW plan creation failed.");
    }

    const double eps = 1e-14;

    /*
        MPI decomposition over the flattened velocity grid.

        alpha = (iu * Nv + iv) * Nw + iw

        Each rank owns a contiguous block of alpha values.
        This mirrors the chunking style used in your existing MPI routine.
    */
    const size_t Nvel = conf.Nu * conf.Nv * conf.Nw;

    const size_t chunk_size = Nvel / static_cast<size_t>(size);
    const size_t remainder  = Nvel % static_cast<size_t>(size);

    const size_t start_alpha =
        static_cast<size_t>(rank) * chunk_size
        + std::min(static_cast<size_t>(rank), remainder);

    const size_t end_alpha =
        start_alpha
        + chunk_size
        + (static_cast<size_t>(rank) < remainder ? 1 : 0);

    const size_t local_N = velocity_indices ? velocity_indices->size() : end_alpha-start_alpha;
    for (size_t i = 0; i < local_N; ++i) {
        size_t tmp = velocity_indices ? (*velocity_indices)[i] : start_alpha+i;

        const size_t iw = tmp % conf.Nw;
        tmp /= conf.Nw;

        const size_t iv = tmp % conf.Nv;
        tmp /= conf.Nv;

        const size_t iu = tmp;

        const double u = conf.u_min + (static_cast<double>(iu) + 0.5) * conf.du;
        const double v = conf.v_min + (static_cast<double>(iv) + 0.5) * conf.dv;
        const double w = conf.w_min + (static_cast<double>(iw) + 0.5) * conf.dw;

        #pragma omp parallel for collapse(2)
        for (size_t iy = 0; iy < Ny; ++iy) {
            for (size_t ix = 0; ix < Nx; ++ix) {
                const double xpos = conf.x_min + static_cast<double>(ix) * conf.dx;
                const double ypos = conf.y_min + static_cast<double>(iy) * conf.dy;

                const double f =
                    eval_f_nufi_ham_lie_Hf_HB_HE_2x3v<double, order>( 
                        n_state,
                        xpos, ypos,
                        u, v, w,
                        coeffs_Ex, coeffs_Ey, coeffs_Ez,
                        coeffs_Bx, coeffs_By, coeffs_Bz,
                        conf
                    );

                const size_t idx = iy * Nx + ix;

                buf[idx][0] = f;
                buf[idx][1] = 0.0;
            }
        }

        fftw_execute(plan_fwd);

        for (size_t my = 0; my < Ny; ++my) {
            const int ky_mode = fourier_mode_1d(my, Ny);
            const double ky =
                two_pi_over_Ly * static_cast<double>(ky_mode);

            for (size_t mx = 0; mx < Nx; ++mx) {
                const int kx_mode = fourier_mode_1d(mx, Nx);
                const double kx =
                    two_pi_over_Lx * static_cast<double>(kx_mode);

                const size_t m = my * Nx + mx;

                const double xi = u * kx + v * ky;
                const double phase = xi * dt;

                const double a = buf[m][0];
                const double b = buf[m][1];

                double G_re, G_im;

                if (std::abs(xi) < eps) {
                    G_re = dt;
                    G_im = 0.0;
                } else {
                    G_re = std::sin(phase) / xi;
                    G_im = -(1.0 - std::cos(phase)) / xi;
                }

                auto accumulate_component =
                    [&](double vel_comp, size_t off_re, size_t off_im)
                {
                    const double K_re = vel_comp * G_re;
                    const double K_im = vel_comp * G_im;

                    const double real_part = a * K_re - b * K_im;
                    const double imag_part = a * K_im + b * K_re;

                    j_hat_local[off_re + m] += weight_v * real_part;
                    j_hat_local[off_im + m] += weight_v * imag_part;
                };

                accumulate_component(u, off_jx_re, off_jx_im);
                accumulate_component(v, off_jy_re, off_jy_im);
                accumulate_component(w, off_jz_re, off_jz_im);
            }
        }
    }

    fftw_destroy_plan(plan_fwd);
    fftw_free(buf);

    MPI_Allreduce(
        j_hat_local.data(),
        j_hat_global.data(),
        static_cast<int>(6 * Nxy),
        MPI_DOUBLE,
        MPI_SUM,
        MPI_COMM_WORLD
    );

    jx_hat_re.assign(j_hat_global.begin() + off_jx_re,
                     j_hat_global.begin() + off_jx_re + Nxy);

    jx_hat_im.assign(j_hat_global.begin() + off_jx_im,
                     j_hat_global.begin() + off_jx_im + Nxy);

    jy_hat_re.assign(j_hat_global.begin() + off_jy_re,
                     j_hat_global.begin() + off_jy_re + Nxy);

    jy_hat_im.assign(j_hat_global.begin() + off_jy_im,
                     j_hat_global.begin() + off_jy_im + Nxy);

    jz_hat_re.assign(j_hat_global.begin() + off_jz_re,
                     j_hat_global.begin() + off_jz_re + Nxy);

    jz_hat_im.assign(j_hat_global.begin() + off_jz_im,
                     j_hat_global.begin() + off_jz_im + Nxy);
}


namespace strang_2nd_order
{

template <typename real, size_t order>
real eval_f_nufi_ham_strang_HE_HB_Hf_HB_HE_2x3v(
    size_t n, real x, real y, real u, real v, real w,
    const std::vector<real>& coeffs_Ex,
    const std::vector<real>& coeffs_Ey,
    const std::vector<real>& coeffs_Ez,
    const std::vector<real>& coeffs_Bx,
    const std::vector<real>& coeffs_By,
    const std::vector<real>& coeffs_Bz,
    const config_t<real>& conf)
{
    const size_t dim = 2;
    const size_t stride_x = 1;
    const size_t stride_y = stride_x*(conf.Nx + order - 1);
    const size_t stride_t = stride_y*(conf.Ny + order - 1);

    for (; n > 0; --n) {

        // 1) Undo final H_E(dt/2)
        {
            const real Ex = eval<real, order>(x, y, &coeffs_Ex[n * stride_t], conf);
            const real Ey = eval<real, order>(x, y, &coeffs_Ey[n * stride_t], conf);
            const real Ez = eval<real, order>(x, y, &coeffs_Ez[n * stride_t], conf);

            u -= real(0.5) * conf.dt * conf.q * Ex;
            v -= real(0.5) * conf.dt * conf.q * Ey;
            w -= real(0.5) * conf.dt * conf.q * Ez;
        }

        // 2) Undo second H_B(dt/2)
        {
            const real Bz     = eval<real, order>(x, &coeffs_Bz[(n - 1) * stride_t], conf);
            const real dEy_dx = eval<real, order, 1>(x, &coeffs_Ey[n * stride_t], conf);
            const real Bz_star = Bz - real(0.5) * conf.dt * dEy_dx;

            const real theta = -real(0.5) * conf.dt * conf.q * Bz_star;

            if (std::abs(theta) > real(1e-12)) {
                const real u_old = u;
                const real v_old = v;

                const real abs_theta = std::abs(theta);
                const real alpha = std::sin(abs_theta) / abs_theta;
                const real beta  = (real(1) - std::cos(abs_theta)) / (abs_theta * abs_theta);

                u = u_old + alpha * v_old * theta - beta * theta * theta * u_old;
                v = v_old - alpha * u_old * theta - beta * theta * theta * v_old;
            }
        }

        // 3) Undo H_f
        x -= conf.dt * u;
        y -= conf.dt * v;

        // 4) Undo first H_B(dt/2)
        {
            const real Bz     = eval<real, order>(x, &coeffs_Bz[(n - 1) * stride_t], conf);
            const real dEy_dx = eval<real, order, 1>(x, &coeffs_Ey[n * stride_t], conf);
            const real Bz_star = Bz - real(0.5) * conf.dt * dEy_dx;

            const real theta = -real(0.5) * conf.dt * conf.q * Bz_star;

            if (std::abs(theta) > real(1e-12)) {
                const real u_old = u;
                const real v_old = v;

                const real abs_theta = std::abs(theta);
                const real alpha = std::sin(abs_theta) / abs_theta;
                const real beta  = (real(1) - std::cos(abs_theta)) / (abs_theta * abs_theta);

                u = u_old + alpha * v_old * theta - beta * theta * theta * u_old;
                v = v_old - alpha * u_old * theta - beta * theta * theta * v_old;
            }
        }

        // 5) Undo first H_E(dt/2)
        {
            const real Ex = eval<real, order>(x, y, &coeffs_Ex[n * stride_t], conf);
            const real Ey = eval<real, order>(x, y, &coeffs_Ey[n * stride_t], conf);
            const real Ez = eval<real, order>(x, y, &coeffs_Ey[n * stride_t], conf);

            u -= real(0.5) * conf.dt * conf.q * Ex;
            v -= real(0.5) * conf.dt * conf.q * Ey;
            w -= real(0.5) * conf.dt * conf.q * Ez;
        }
    }

    return conf.f0_2x3v(x, y, u, v, w);
}


}

}

}

namespace dim3
{

template <typename real, size_t order>
real eval_ftilda( size_t n, real x, real y, real z,
                            real u, real v, real w,
                  const real *coeffs, const config_t<real> &conf )
{
    if ( n == 0 ) return conf.f0(x,y,z,u,v,w);

    const size_t stride_x = 1;
    const size_t stride_y = stride_x*(conf.Nx + order - 1);
    const size_t stride_z = stride_y*(conf.Ny + order - 1);
    const size_t stride_t = stride_z*(conf.Nz + order - 1);

    real Ex, Ey, Ez;
    const real *c;

    // We omit the initial half-step.

    while ( --n )
    {
        x -= conf.dt*u;
        y -= conf.dt*v;
        z -= conf.dt*w;

        c  = coeffs + n*stride_t;
        Ex = -eval<real,order,1,0,0>( x, y, z, c, conf );
        Ey = -eval<real,order,0,1,0>( x, y, z, c, conf );
        Ez = -eval<real,order,0,0,1>( x, y, z, c, conf );

        u += conf.dt*Ex;
        v += conf.dt*Ey;
        w += conf.dt*Ez;
    }

    // The final half-step.
    x -= conf.dt*u;
    y -= conf.dt*v;
    z -= conf.dt*w;

    c  = coeffs + n*stride_t;
    Ex = -eval<real,order,1,0,0>( x, y, z, c, conf );
    Ey = -eval<real,order,0,1,0>( x, y, z, c, conf );
    Ez = -eval<real,order,0,0,1>( x, y, z, c, conf );

    u += 0.5*conf.dt*Ex;
    v += 0.5*conf.dt*Ey;
    w += 0.5*conf.dt*Ez;

    return conf.f0( x, y, z, u, v, w );
}

template <typename real, size_t order>
real eval_f( size_t n, real x, real y, real z,
                       real u, real v, real w,
             const real *coeffs, const config_t<real> &conf )
{
    if ( n == 0 ) return conf.f0(x,y,z,u,v,w);

    const size_t stride_x = 1;
    const size_t stride_y = stride_x*(conf.Nx + order - 1);
    const size_t stride_z = stride_y*(conf.Ny + order - 1);
    const size_t stride_t = stride_z*(conf.Nz + order - 1);

    real Ex, Ey, Ez;
    const real *c;

    // Initial half-step.
    c  = coeffs + n*stride_t;
    Ex = -eval<real,order,1,0,0>( x, y, z, c, conf );
    Ey = -eval<real,order,0,1,0>( x, y, z, c, conf );
    Ez = -eval<real,order,0,0,1>( x, y, z, c, conf );

    u += 0.5*conf.dt*Ex;
    v += 0.5*conf.dt*Ey;
    w += 0.5*conf.dt*Ez;

    while ( --n )
    {
        x -= conf.dt*u;
        y -= conf.dt*v;
        z -= conf.dt*w;

        c  = coeffs + n*stride_t;
        Ex = -eval<real,order,1,0,0>( x, y, z, c, conf );
        Ey = -eval<real,order,0,1,0>( x, y, z, c, conf );
        Ez = -eval<real,order,0,0,1>( x, y, z, c, conf );

        u += conf.dt*Ex;
        v += conf.dt*Ey;
        w += conf.dt*Ez;
    }

    // Final half-step.
    x -= conf.dt*u;
    y -= conf.dt*v;
    z -= conf.dt*w;

    c  = coeffs + n*stride_t;
    Ex = -eval<real,order,1,0,0>( x, y, z, c, conf );
    Ey = -eval<real,order,0,1,0>( x, y, z, c, conf );
    Ez = -eval<real,order,0,0,1>( x, y, z, c, conf );

    u += 0.5*conf.dt*Ex;
    v += 0.5*conf.dt*Ey;
    w += 0.5*conf.dt*Ez;

    return conf.f0(x,y,z,u,v,w);
}

template <typename real, size_t order>
real eval_f( size_t n, size_t index_x, size_t index_y, size_t index_z,
                       size_t index_u, size_t index_v, size_t index_w,
             const real *coeffs, const config_t<real> &conf )
{
	real x = conf.x_min + index_x*conf.dx;
	real y = conf.y_min + index_y*conf.dy;
	real z = conf.z_min + index_z*conf.dz;
	real u = conf.u_min + index_u*conf.du;
	real v = conf.v_min + index_v*conf.dv;
	real w = conf.w_min + index_w*conf.dw;

    if ( n == 0 ) return conf.f0(x,y,z,u,v,w);

    const size_t stride_x = 1;
    const size_t stride_y = stride_x*(conf.Nx + order - 1);
    const size_t stride_z = stride_y*(conf.Ny + order - 1);
    const size_t stride_t = stride_z*(conf.Nz + order - 1);

    real Ex, Ey, Ez;
    const real *c;

    // Initial half-step.
    c  = coeffs + n*stride_t;
    Ex = -eval<real,order,1,0,0>( x, y, z, c, conf );
    Ey = -eval<real,order,0,1,0>( x, y, z, c, conf );
    Ez = -eval<real,order,0,0,1>( x, y, z, c, conf );

    u += 0.5*conf.dt*Ex;
    v += 0.5*conf.dt*Ey;
    w += 0.5*conf.dt*Ez;

    while ( --n )
    {
        x -= conf.dt*u;
        y -= conf.dt*v;
        z -= conf.dt*w;

        c  = coeffs + n*stride_t;
        Ex = -eval<real,order,1,0,0>( x, y, z, c, conf );
        Ey = -eval<real,order,0,1,0>( x, y, z, c, conf );
        Ez = -eval<real,order,0,0,1>( x, y, z, c, conf );

        u += conf.dt*Ex;
        v += conf.dt*Ey;
        w += conf.dt*Ez;
    }

    // Final half-step.
    x -= conf.dt*u;
    y -= conf.dt*v;
    z -= conf.dt*w;

    c  = coeffs + n*stride_t;
    Ex = -eval<real,order,1,0,0>( x, y, z, c, conf );
    Ey = -eval<real,order,0,1,0>( x, y, z, c, conf );
    Ez = -eval<real,order,0,0,1>( x, y, z, c, conf );

    u += 0.5*conf.dt*Ex;
    v += 0.5*conf.dt*Ey;
    w += 0.5*conf.dt*Ez;

    return conf.f0(x,y,z,u,v,w);
}


template <typename real, size_t order>
real eval_rho( size_t n, size_t l, const real *coeffs, const config_t<real> &conf )
{
    const size_t k   = l   / (conf.Nx * conf.Ny);
    const size_t tmp = l   % (conf.Nx * conf.Ny);
    const size_t j   = tmp / conf.Nx;
    const size_t i   = tmp % conf.Nx;

    const real x = conf.x_min + i*conf.dx; 
    const real y = conf.y_min + j*conf.dy; 
    const real z = conf.z_min + k*conf.dz; 

    const real du = (conf.u_max-conf.u_min) / conf.Nu;
    const real dv = (conf.v_max-conf.v_min) / conf.Nv;
    const real dw = (conf.w_max-conf.w_min) / conf.Nw;

    const real u_min = conf.u_min + 0.5*du;
    const real v_min = conf.v_min + 0.5*dv;
    const real w_min = conf.w_min + 0.5*dw;

    real rho = 0;
    for ( size_t kk = 0; kk < conf.Nw; ++kk )
    for ( size_t jj = 0; jj < conf.Nv; ++jj )
    for ( size_t ii = 0; ii < conf.Nu; ++ii )
    {
        real u = u_min + ii*du;
        real v = v_min + jj*dv;
        real w = w_min + kk*dw;

        rho += eval_ftilda<real,order>( n, x, y, z, u, v, w, coeffs, conf );
    }
    rho = 1 - du*dv*dw*rho;
    
    return rho;
}


template <typename real>
arma::Mat<real> exp_J(real vx, real vy, real vz, real tol = 1e-16)
{
    arma::Col<real> v({vx,vy,vz});

    real theta = arma::norm(v);
    if(theta < tol){
        return arma::Mat<real>(3,3,arma::fill::eye);
    }

    arma::mat J_v(3,3,arma::fill::zeros);
    J_v(0,1) = v(2);
    J_v(0,2) = -v(1);
    J_v(1,0) = -v(2);
    J_v(1,2) = v(0);
    J_v(2,0) = v(1);
    J_v(2,1) = -v(0);

    return arma::Mat<real>(3,3,arma::fill::eye) + std::sin(theta)/theta * J_v + (1-std::cos(theta))/theta * J_v * J_v;
}

template <typename real>
arma::Mat<real> exp_J(const arma::Col<real>& v, real tol = 1e-16)
{
    real theta = arma::norm(v);
    if(theta < tol){
        return arma::Mat<real>(3,3,arma::fill::eye);
    }

    arma::mat J_v(3,3,arma::fill::zeros);
    J_v(0,1) = v(2);
    J_v(0,2) = -v(1);
    J_v(1,0) = -v(2);
    J_v(1,2) = v(0);
    J_v(2,0) = v(1);
    J_v(2,1) = -v(0);

    return arma::Mat<real>(3,3,arma::fill::eye) + std::sin(theta)/theta * J_v + (1-std::cos(theta))/theta * J_v * J_v;
}

template <typename real>
void exp_J(arma::Mat<real>& J_v, const arma::Col<real>& v, real tol = 1e-16)
{
    real theta = arma::norm(v);
    if(theta < tol){
        J_v = arma::Mat<real>(3,3,arma::fill::eye);
    } else {
        J_v(0,0) = 0;
        J_v(0,1) = v(2);
        J_v(0,2) = -v(1);
        J_v(1,0) = -v(2);
        J_v(1,1) = 0;
        J_v(1,2) = v(0);
        J_v(2,0) = v(1);
        J_v(2,1) = -v(0);
        J_v(2,2) = 0;

        J_v = std::sin(theta)/theta * J_v + (1-std::cos(theta))/theta * J_v * J_v;
        J_v(0,0) += 1;
        J_v(1,1) += 1;
        J_v(2,2) += 1;
    }
}

template <typename real,size_t order>
arma::Col<real> rot(size_t n, real x, real y, real z, 
        const std::vector<std::vector<real>>& coeff, config_t<real> conf)
{
    size_t stride_t = (conf.Nx + order - 1) *
                    (conf.Ny + order - 1) *
	    		    (conf.Nz + order - 1);

    return arma::Col<real>({
        eval<real,order,0,1,0>(x,y,z,coeff[2].data() + n*stride_t,conf) - eval<real,order,0,0,1>(x,y,z,coeff[1].data() + n*stride_t,conf),
        eval<real,order,0,0,1>(x,y,z,coeff[0].data() + n*stride_t,conf) - eval<real,order,1,0,0>(x,y,z,coeff[2].data() + n*stride_t,conf),
        eval<real,order,1,0,0>(x,y,z,coeff[1].data() + n*stride_t,conf) - eval<real,order,0,1,0>(x,y,z,coeff[0].data() + n*stride_t,conf)
    });
}

template <typename real,size_t order>
arma::Col<real> rot(size_t n, real x, real y, real z, 
                const std::vector<real>& coeff, config_t<real> conf)
{
    // Storage of coefficients now such spatial grid data aligned for 
    // fixed time and component.
    size_t stride_t = (conf.Nx + order - 1) *
                        (conf.Ny + order - 1) *
                        (conf.Nz + order - 1);

    const size_t dim = 3;
    const size_t Nx_ext = conf.Nx + order - 1;
    const size_t Ny_ext = conf.Ny + order - 1;
    const size_t Nz_ext = conf.Nz + order - 1;
    const size_t Nspace = Nx_ext * Ny_ext * Nz_ext;

    return arma::Col<real>({
        eval<real,order,0,1,0>(x,y,z,coeff.data() + idx_base(n,2,0,0,0,Nx_ext,Ny_ext,Nz_ext,conf.Nt),conf) 
                - eval<real,order,0,0,1>(x,y,z,coeff.data() + idx_base(n,1,0,0,0,Nx_ext,Ny_ext,Nz_ext,conf.Nt),conf),
        eval<real,order,0,0,1>(x,y,z,coeff.data() + idx_base(n,0,0,0,0,Nx_ext,Ny_ext,Nz_ext,conf.Nt),conf) 
                - eval<real,order,1,0,0>(x,y,z,coeff.data() + idx_base(n,2,0,0,0,Nx_ext,Ny_ext,Nz_ext,conf.Nt),conf),
        eval<real,order,1,0,0>(x,y,z,coeff.data() + idx_base(n,1,0,0,0,Nx_ext,Ny_ext,Nz_ext,conf.Nt),conf) 
                - eval<real,order,0,1,0>(x,y,z,coeff.data() + idx_base(n,0,0,0,0,Nx_ext,Ny_ext,Nz_ext,conf.Nt),conf)
    });
}


template <typename real,size_t order>
arma::Col<real> rot_rot(size_t n, real x, real y, real z, 
        const std::vector<std::vector<real>>& coeff, config_t<real> conf)
{
    size_t stride_t = (conf.Nx + order - 1) *
                        (conf.Ny + order - 1) *
                        (conf.Nz + order - 1);

    return arma::Col<real>({
        eval<real,order,1,1,0>(x,y,z,coeff[1].data() + n*stride_t,conf) + eval<real,order,1,0,1>(x,y,z,coeff[2].data() + n*stride_t,conf),
        eval<real,order,1,1,0>(x,y,z,coeff[0].data() + n*stride_t,conf) + eval<real,order,0,1,1>(x,y,z,coeff[2].data() + n*stride_t,conf),
        eval<real,order,1,0,1>(x,y,z,coeff[0].data() + n*stride_t,conf) + eval<real,order,0,1,1>(x,y,z,coeff[1].data() + n*stride_t,conf)
    });
}

template <typename real,size_t order>
arma::Col<real> rot_rot(size_t n, real x, real y, real z, 
            const std::vector<real>& coeff, config_t<real> conf)
{
    // Storage of coefficients now such spatial grid data aligned for 
    // fixed time and component.
    size_t stride_t = (conf.Nx + order - 1) *
                      (conf.Ny + order - 1) *
                      (conf.Nz + order - 1);

    const size_t dim = 3;
    const size_t Nx_ext = conf.Nx + order - 1;
    const size_t Ny_ext = conf.Ny + order - 1;
    const size_t Nz_ext = conf.Nz + order - 1;
    const size_t Nspace = Nx_ext * Ny_ext * Nz_ext;

    return arma::Col<real>({
        eval<real,order,1,1,0>(x,y,z,coeff.data() + idx_base(n,1,0,0,0,Nx_ext,Ny_ext,Nz_ext,conf.Nt),conf) 
                    + eval<real,order,1,0,1>(x,y,z,coeff.data() + idx_base(n,2,0,0,0,Nx_ext,Ny_ext,Nz_ext,conf.Nt),conf),
        eval<real,order,1,1,0>(x,y,z,coeff.data() + idx_base(n,0,0,0,0,Nx_ext,Ny_ext,Nz_ext,conf.Nt),conf) 
                    + eval<real,order,0,1,1>(x,y,z,coeff.data() + idx_base(n,2,0,0,0,Nx_ext,Ny_ext,Nz_ext,conf.Nt),conf),
        eval<real,order,1,0,1>(x,y,z,coeff.data() + idx_base(n,0,0,0,0,Nx_ext,Ny_ext,Nz_ext,conf.Nt),conf) 
                    + eval<real,order,0,1,1>(x,y,z,coeff.data() + idx_base(n,1,0,0,0,Nx_ext,Ny_ext,Nz_ext,conf.Nt),conf)
    });
}

template <typename real, size_t order> 
real eval_f_lie_fBE(size_t n, real x, real y, real z,
    real u, real v, real w, const std::vector<std::vector<real>>& coeffs_E, 
    const std::vector<std::vector<real>>& coeffs_B, const std::vector<std::vector<real>>& coeffs_j_hat, 
    const config_t<real> &conf )
{
    const size_t stride_x = 1;
    const size_t stride_y = stride_x*(conf.Nx + order - 1);
    const size_t stride_z = stride_y*(conf.Ny + order - 1);
    const size_t stride_t = stride_z*(conf.Nz + order - 1);

    // Introduce helper variables.
    arma::Col<real> E2(3,arma::fill::zeros);
    arma::Col<real> B0(3,arma::fill::zeros);
    arma::Col<real> j_hat(3,arma::fill::zeros);

    arma::Col<real> x_vec({x,y,z});
    arma::Col<real> v_vec({u,v,w});
    
    for(; n > 0; n--){
        stopwatch<double> timer_loop;
        B0(0) = eval<real,order>(x_vec(0), x_vec(1), x_vec(2), coeffs_B[0].data() + (n-1)*stride_t, conf);
        B0(1) = eval<real,order>(x_vec(0), x_vec(1), x_vec(2), coeffs_B[1].data() + (n-1)*stride_t, conf);
        B0(2) = eval<real,order>(x_vec(0), x_vec(1), x_vec(2), coeffs_B[2].data() + (n-1)*stride_t, conf);

        j_hat(0) = eval<real,order>(x_vec(0), x_vec(1), x_vec(2), coeffs_j_hat[0].data() + (n-1)*stride_t, conf);
        j_hat(1) = eval<real,order>(x_vec(0), x_vec(1), x_vec(2), coeffs_j_hat[1].data() + (n-1)*stride_t, conf);
        j_hat(2) = eval<real,order>(x_vec(0), x_vec(1), x_vec(2), coeffs_j_hat[2].data() + (n-1)*stride_t, conf);

        E2(0) = eval<real,order>(x_vec(0), x_vec(1), x_vec(2), coeffs_E[0].data() + (n-1)*stride_t, conf);
        E2(1) = eval<real,order>(x_vec(0), x_vec(1), x_vec(2), coeffs_E[1].data() + (n-1)*stride_t, conf);
        E2(2) = eval<real,order>(x_vec(0), x_vec(1), x_vec(2), coeffs_E[2].data() + (n-1)*stride_t, conf);

        E2 = E2 - conf.dt * conf.q/conf.m * j_hat;

        E2(0) = E2(0) + conf.dt * ( eval<real,order,0,1,0>(x_vec(0), x_vec(1), x_vec(2),coeffs_B[2].data()+(n-1)*stride_t,conf) 
                                    - eval<real,order,0,0,1>(x_vec(0), x_vec(1), x_vec(2),coeffs_B[1].data()+(n-1)*stride_t,conf));
        E2(1) = E2(1) + conf.dt * ( eval<real,order,0,0,1>(x_vec(0), x_vec(1), x_vec(2),coeffs_B[0].data()+(n-1)*stride_t,conf) 
                                    - eval<real,order,1,0,0>(x_vec(0), x_vec(1), x_vec(2),coeffs_B[2].data()+(n-1)*stride_t,conf));
        E2(2) = E2(2) + conf.dt * ( eval<real,order,1,0,0>(x_vec(0), x_vec(1), x_vec(2),coeffs_B[1].data()+(n-1)*stride_t,conf) 
                                    - eval<real,order,0,1,0>(x_vec(0), x_vec(1), x_vec(2),coeffs_B[0].data()+(n-1)*stride_t,conf));

        arma::Mat<real> J_B = exp_J<real>(-conf.dt*conf.q/conf.m*B0);

        v_vec = J_B * (v_vec - conf.dt * conf.q/conf.m * E2);
        x_vec = x_vec - conf.dt * v_vec;
    }

    return conf.f0(x_vec(0), x_vec(1), x_vec(2), v_vec(0), v_vec(1), v_vec(2));
}

template <typename real, size_t order>
void eval_j_hat(size_t n, std::vector<std::vector<real>>& j_hat, 
    const std::vector<std::vector<real>>& coeffs_E, const std::vector<std::vector<real>>& coeffs_B,
    const std::vector<std::vector<real>>& coeffs_j_hat, const config_t<real> &conf )
{
    #pragma omp parallel for
    for(size_t l = 0; l < conf.Nx*conf.Ny*conf.Nz; l++){
        
        size_t iz   = l   / (conf.Nx * conf.Ny);
        size_t tmp  = l   % (conf.Nx * conf.Ny);
        size_t iy   = tmp / conf.Nx;
        size_t ix   = tmp % conf.Nx;
    
        real x = conf.x_min + ix*conf.dx; 
        real y = conf.y_min + iy*conf.dy; 
        real z = conf.z_min + iz*conf.dz; 

        real sum0 = 0, sum1 = 0, sum2 = 0;
        #pragma omp parallel for collapse(3) reduction(+:sum0,sum1,sum2)
        for(size_t iu = 0; iu < conf.Nu; iu++)
        for(size_t iv = 0; iv < conf.Nv; iv++)
        for(size_t iw = 0; iw < conf.Nw; iw++){
            real u = conf.u_min + (iu + 0.5) * conf.du;
            real v = conf.v_min + (iv + 0.5) * conf.dv;
            real w = conf.w_min + (iw + 0.5) * conf.dw;

            real f_half = eval_f_lie_fBE<real,order>(n, x - 0.5*conf.dt*u, y - 0.5*conf.dt*v, z - 0.5*conf.dt*w, 
                                                        u, v, w, coeffs_E, coeffs_B, coeffs_j_hat, conf );

            sum0 += u * f_half;
            sum1 += v * f_half;
            sum2 += w * f_half;
        }
        j_hat[0][l] = sum0 * conf.du * conf.dv * conf.dw;
        j_hat[1][l] = sum1 * conf.du * conf.dv * conf.dw;
        j_hat[2][l] = sum2 * conf.du * conf.dv * conf.dw;
    }
}


template <typename real, size_t order, bool single_species = true>
real eval_f_lie_fBE(size_t n, real x, real y, real z,
    real u, real v, real w, const std::vector<real>& coeffs_E,
    const std::vector<real>& coeffs_B, const std::vector<real>& coeffs_j_hat,
    const config_t<real>& conf)
{
    const size_t dim = 3;
    const size_t Nx_ext = conf.Nx + order - 1;
    const size_t Ny_ext = conf.Ny + order - 1;
    const size_t Nz_ext = conf.Nz + order - 1;
    const size_t Nspace = Nx_ext * Ny_ext * Nz_ext;
    const size_t stride_spatial = 1;
    const size_t stride_comp = dim * stride_spatial;
    const size_t stride_t = stride_comp * Nspace;

    arma::Col<real> E2(3, arma::fill::zeros);
    arma::Col<real> B0(3, arma::fill::zeros);
    arma::Col<real> j_hat(3, arma::fill::zeros);

    arma::Col<real> x_vec({x, y, z});
    arma::Col<real> v_vec({u, v, w});

    for (; n > 0; n--) {
        for (size_t d = 0; d < 3; ++d) {
            // Using the previous time step, i.e., n-1
            B0(d) = eval<real, order>(x_vec(0), x_vec(1), x_vec(2),
                        &coeffs_B[idx_base(n - 1, d, 0, 0, 0, Nx_ext, Ny_ext, Nz_ext, conf.Nt)], 
                        conf);

            
            // Remark: I probably don't need j_hat here. E_3 = E_2 = E(n). If that was anyway computed 
            // before this method is called, then j_hat is not necessary here and it's storage can be
            // avoided...
            j_hat(d) = eval<real, order>(x_vec(0), x_vec(1), x_vec(2),
                        &coeffs_j_hat[idx_base(n - 1, d, 0, 0, 0, Nx_ext, Ny_ext, Nz_ext, conf.Nt)], 
                        conf);

            E2(d) = eval<real, order>(x_vec(0), x_vec(1), x_vec(2),
                        &coeffs_E[idx_base(n - 1, d, 0, 0, 0, Nx_ext, Ny_ext, Nz_ext, conf.Nt)], 
                        conf);
        }

        // Apply the correction to E2
        if(single_species){
            E2 -= conf.dt * conf.q * j_hat; // Check this sign!
        } else {
            E2 -= conf.dt * j_hat;
        }
        // Add the curl(B) term for E2
        E2 += conf.dt * rot<real,order>(n-1,x_vec(0),x_vec(1),x_vec(2),coeffs_B,conf);

        // This may be wrong. It probably should be dt * q/m without the (-1).
        arma::Mat<real> J_B = exp_J<real>(-conf.dt * conf.q / conf.m * B0); 

        // Update velocity and position
        // Also here this should be (+1) instead of (-1) to not hard-code electrons!
        v_vec = J_B * (v_vec -  conf.dt * conf.q / conf.m * E2);
        x_vec -= conf.dt * v_vec;
    }

    return conf.f0(x_vec(0), x_vec(1), x_vec(2), v_vec(0), v_vec(1), v_vec(2));
}


template <typename real, size_t order>
real eval_f_lie_EBf(size_t n, real x, real y, real z,
    real u, real v, real w, const std::vector<real>& coeffs_E,
    const std::vector<real>& coeffs_B, const config_t<real>& conf)
{
    // F(t) = Ham_f o Ham_B o Ham_E o F(0).

    const size_t dim = 3;
    const size_t Nx_ext = conf.Nx + order - 1;
    const size_t Ny_ext = conf.Ny + order - 1;
    const size_t Nz_ext = conf.Nz + order - 1;
    const size_t Nspace = Nx_ext * Ny_ext * Nz_ext;
    const size_t stride_spatial = 1;
    const size_t stride_comp = dim * stride_spatial;
    const size_t stride_t = stride_comp * Nspace;

    double qm = conf.q / conf.m;

    arma::Col<real> x_vec({x, y, z});
    arma::Col<real> v_vec({u, v, w});
    arma::Col<real> B0({0,0,0});
    arma::Col<real> E0({0,0,0});
    arma::Col<real> A({0,0,0});

    for (; n > 0; n--) {
        x_vec = x_vec - conf.dt * v_vec;
        for(size_t d = 0; d < 3; d++){
            B0(d) = eval<real, order>(x_vec(0), x_vec(1), x_vec(2),
                        &coeffs_B[idx_base(n - 1, d, 0, 0, 0, Nx_ext, Ny_ext, Nz_ext, conf.Nt)], 
                        conf);
            E0(d) = eval<real, order>(x_vec(0), x_vec(1), x_vec(2),
                        &coeffs_E[idx_base(n - 1, d, 0, 0, 0, Nx_ext, Ny_ext, Nz_ext, conf.Nt)], 
                        conf);
        }

        A = B0 - conf.dt * rot<real,order>(n-1,x_vec(0),x_vec(1),x_vec(2),coeffs_E,conf);
        arma::Mat<real> J = exp_J<real>(- qm * conf.dt * A);
        v_vec = J*v_vec - conf.dt * qm * E0;
    }

    return conf.f0(x_vec(0), x_vec(1), x_vec(2), v_vec(0), v_vec(1), v_vec(2));
}

template <typename real, size_t order>
real eval_f_lie_EBf_HB_Strang_split(size_t n, real x, real y, real z,
    real u, real v, real w, const std::vector<real>& coeffs_E,
    const std::vector<real>& coeffs_B, const config_t<real>& conf)
{
    // F(t) = Ham_f o Ham_B o Ham_E o F(0).

    const size_t dim = 3;
    const size_t Nx_ext = conf.Nx + order - 1;
    const size_t Ny_ext = conf.Ny + order - 1;
    const size_t Nz_ext = conf.Nz + order - 1;

    double qm = conf.q / conf.m;

    arma::Col<real> x_vec({x, y, z});
    arma::Col<real> v_vec({u, v, w});
    arma::Col<real> B0({0,0,0});
    arma::Col<real> E0({0,0,0});
    arma::Col<real> A({0,0,0});

    // Local helper: Strang shear-splitting approximation of v <- exp([b]_x dt) v,
    // with b = (-qm)*A (so that dt*b = -qm*dt*A matches your exp_J argument).
    auto apply_B_strang_splitting = [&](arma::Col<real>& vv,
                                        const arma::Col<real>& Avec)
    {
        const real dt = conf.dt;

        // b = (-qm) * A
        const real b1 = (real)(-qm) * Avec(0);
        const real b2 = (real)(-qm) * Avec(1);
        const real b3 = (real)(-qm) * Avec(2);

        const real h  = (real)0.5 * dt;

        // We implement:
        // Phi1(h): v1 += h*(v2*b3 - v3*b2)
        // Phi2(h): v2 += h*(v3*b1 - v1*b3)
        // Phi3(dt): v3 += dt*(v1*b2 - v2*b1)
        // Phi2(h), Phi1(h)

        real v1 = vv(0), v2 = vv(1), v3 = vv(2);

        // Phi1(h)
        v1 += h * (v2*b3 - v3*b2);

        // Phi2(h) (uses updated v1)
        v2 += h * (v3*b1 - v1*b3);

        // Phi3(dt) (uses updated v1,v2)
        v3 += dt * (v1*b2 - v2*b1);

        // Phi2(h) again (uses updated v3 and current v1)
        v2 += h * (v3*b1 - v1*b3);

        // Phi1(h) again (uses updated v2,v3)
        v1 += h * (v2*b3 - v3*b2);

        vv(0) = v1; vv(1) = v2; vv(2) = v3;
    };

    for (; n > 0; n--) {
        // H_f backward: x <- x - dt v
        x_vec = x_vec - conf.dt * v_vec;

        // fields at time (n-1)
        for(size_t d = 0; d < 3; d++){
            B0(d) = eval<real, order>(x_vec(0), x_vec(1), x_vec(2),
                        &coeffs_B[idx_base(n - 1, d, 0, 0, 0, Nx_ext, Ny_ext, Nz_ext, conf.Nt)],
                        conf);
            E0(d) = eval<real, order>(x_vec(0), x_vec(1), x_vec(2),
                        &coeffs_E[idx_base(n - 1, d, 0, 0, 0, Nx_ext, Ny_ext, Nz_ext, conf.Nt)],
                        conf);
        }

        // same A you used for exp_J
        A = B0 - conf.dt * rot<real,order>(n-1, x_vec(0), x_vec(1), x_vec(2), coeffs_E, conf);

        // --- old (expensive):
        // arma::Mat<real> J = exp_J<real>(- qm * conf.dt * A);
        // v_vec = J*v_vec - conf.dt * qm * E0;

        // --- new (cheaper): v <- approx exp([ -qm*A ]_x dt) v
        apply_B_strang_splitting(v_vec, A);

        // electric kick (unchanged)
        v_vec = v_vec - conf.dt * (real)qm * E0;
    }

    return conf.f0(x_vec(0), x_vec(1), x_vec(2), v_vec(0), v_vec(1), v_vec(2));
}

template <typename real, size_t order>
void eval_flow_map_EBf(size_t n, real& x, real& y, real& z,
    real& u, real& v, real& w, const std::vector<real>& coeffs_E,
    const std::vector<real>& coeffs_B, const config_t<real>& conf)
{
    // F(t) = Ham_f o Ham_B o Ham_E o F(0).

    const size_t dim = 3;
    const size_t Nx_ext = conf.Nx + order - 1;
    const size_t Ny_ext = conf.Ny + order - 1;
    const size_t Nz_ext = conf.Nz + order - 1;
    const size_t Nspace = Nx_ext * Ny_ext * Nz_ext;
    const size_t stride_spatial = 1;
    const size_t stride_comp = dim * stride_spatial;
    const size_t stride_t = stride_comp * Nspace;

    double qm = conf.q / conf.m;

    arma::Col<real> x_vec({x, y, z});
    arma::Col<real> v_vec({u, v, w});
    arma::Col<real> B0({0,0,0});
    arma::Col<real> E0({0,0,0});
    arma::Col<real> A({0,0,0});

    for (; n > 0; n--) {
        x_vec = x_vec - conf.dt * v_vec;
        for(size_t d = 0; d < 3; d++){
            B0(d) = eval<real, order>(x_vec(0), x_vec(1), x_vec(2),
                        &coeffs_B[idx_base(n - 1, d, 0, 0, 0, Nx_ext, Ny_ext, Nz_ext, conf.Nt)], 
                        conf);
            E0(d) = eval<real, order>(x_vec(0), x_vec(1), x_vec(2),
                        &coeffs_E[idx_base(n - 1, d, 0, 0, 0, Nx_ext, Ny_ext, Nz_ext, conf.Nt)], 
                        conf);
        }

        A = B0 - conf.dt * rot<real,order>(n-1,x_vec(0),x_vec(1),x_vec(2),coeffs_E,conf);
        arma::Mat<real> J = exp_J<real>(- qm * conf.dt * A);
        v_vec = J*v_vec - conf.dt * qm * E0;
    }

    x = x_vec(0);
    y = x_vec(1);
    z = x_vec(2);

    u = v_vec(0);
    v = v_vec(1);
    w = v_vec(2);
}


template <typename real, size_t order>
void eval_j_full_EBf(size_t n, std::vector<real>& j, const std::vector<real>& coeffs_E, 
    const std::vector<real>& coeffs_B, const config_t<real> &conf )
{
    #pragma omp parallel for
    for(size_t l = 0; l < conf.Nx*conf.Ny*conf.Nz; l++){
        
        size_t iz   = l   / (conf.Nx * conf.Ny);
        size_t tmp  = l   % (conf.Nx * conf.Ny);
        size_t iy   = tmp / conf.Nx;
        size_t ix   = tmp % conf.Nx;
    
        real x = conf.x_min + ix*conf.dx; 
        real y = conf.y_min + iy*conf.dy; 
        real z = conf.z_min + iz*conf.dz; 

        real sum0 = 0, sum1 = 0, sum2 = 0;
        #pragma omp parallel for collapse(3) reduction(+:sum0,sum1,sum2)
        for(size_t iu = 0; iu < conf.Nu; iu++)
        for(size_t iv = 0; iv < conf.Nv; iv++)
        for(size_t iw = 0; iw < conf.Nw; iw++){
            real u = conf.u_min + (iu + 0.5) * conf.du;
            real v = conf.v_min + (iv + 0.5) * conf.dv;
            real w = conf.w_min + (iw + 0.5) * conf.dw;

            real f = eval_f_lie_EBf<real,order>(n, x, y, z, u, v, w, coeffs_E, coeffs_B, conf);

            sum0 += u * f;
            sum1 += v * f;
            sum2 += w * f;
        }
        j[l] = conf.q * sum0 * conf.du * conf.dv * conf.dw;
        j[l + conf.Nx*conf.Ny*conf.Nz] = conf.q * sum1 * conf.du * conf.dv * conf.dw;
        j[l + 2*conf.Nx*conf.Ny*conf.Nz] = conf.q * sum2 * conf.du * conf.dv * conf.dw;
    }
}

template <typename real, size_t order>
void eval_j_full_EBf_MPI(
    size_t n,
    std::vector<real>& j,
    const std::vector<real>& coeffs_E,
    const std::vector<real>& coeffs_B,
    const config_t<real> &conf )
{
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const size_t Nspace = conf.Nx * conf.Ny * conf.Nz;

    // -------------------------
    // balanced decomposition of configuration space
    // -------------------------
    size_t base = Nspace / size;
    size_t rem  = Nspace % size;

    size_t Nloc = base + (rank < rem ? 1 : 0);
    size_t l0   = base * rank + std::min((size_t)rank, rem);
    size_t lend = l0 + Nloc;

    // -------------------------
    // MPI-parallel configuration loop
    // -------------------------
    for(size_t l = l0; l < lend; l++)
    {
        size_t iz   = l / (conf.Nx * conf.Ny);
        size_t tmp  = l % (conf.Nx * conf.Ny);
        size_t iy   = tmp / conf.Nx;
        size_t ix   = tmp % conf.Nx;

        real x = conf.x_min + ix*conf.dx;
        real y = conf.y_min + iy*conf.dy;
        real z = conf.z_min + iz*conf.dz;

        real sum0 = 0;
        real sum1 = 0;
        real sum2 = 0;

        // OpenMP over velocity space
        #pragma omp parallel for collapse(3) reduction(+:sum0,sum1,sum2)
        for(size_t iu = 0; iu < conf.Nu; iu++)
        for(size_t iv = 0; iv < conf.Nv; iv++)
        for(size_t iw = 0; iw < conf.Nw; iw++)
        {
            real u = conf.u_min + (iu + 0.5) * conf.du;
            real v = conf.v_min + (iv + 0.5) * conf.dv;
            real w = conf.w_min + (iw + 0.5) * conf.dw;

            /* real f = eval_f_lie_EBf<real,order>(
                n, x, y, z, u, v, w, coeffs_E, coeffs_B, conf
            ); */

            real f = eval_f_lie_EBf_HB_Strang_split<real,order>(
                n, x, y, z, u, v, w, coeffs_E, coeffs_B, conf
            );

            sum0 += u * f;
            sum1 += v * f;
            sum2 += w * f;
        }

        real pref = conf.q * conf.du * conf.dv * conf.dw;

        j[l]                         = pref * sum0;
        j[l + Nspace]                = pref * sum1;
        j[l + 2*Nspace]              = pref * sum2;
    }
}

template <typename real, size_t order>
void eval_rho_full_EBf(size_t n, std::vector<real>& rho, const std::vector<real>& coeffs_E, 
    const std::vector<real>& coeffs_B, const config_t<real> &conf )
{
    #pragma omp parallel for
    for(size_t l = 0; l < conf.Nx*conf.Ny*conf.Nz; l++){
        
        size_t iz   = l   / (conf.Nx * conf.Ny);
        size_t tmp  = l   % (conf.Nx * conf.Ny);
        size_t iy   = tmp / conf.Nx;
        size_t ix   = tmp % conf.Nx;
    
        real x = conf.x_min + ix*conf.dx; 
        real y = conf.y_min + iy*conf.dy; 
        real z = conf.z_min + iz*conf.dz; 

        real sum = 0;
        #pragma omp parallel for collapse(3) reduction(+:sum)
        for(size_t iu = 0; iu < conf.Nu; iu++)
        for(size_t iv = 0; iv < conf.Nv; iv++)
        for(size_t iw = 0; iw < conf.Nw; iw++){
            real u = conf.u_min + (iu + 0.5) * conf.du;
            real v = conf.v_min + (iv + 0.5) * conf.dv;
            real w = conf.w_min + (iw + 0.5) * conf.dw;

            real f = eval_f_lie_EBf<real,order>(n, x, y, z, u, v, w, coeffs_E, coeffs_B, conf);

            sum += f;
        }
        rho[l] = conf.q * sum * conf.du * conf.dv * conf.dw;
    }
}

template <typename real, size_t order>
void eval_rho_full_EBf_MPI(size_t n, std::vector<real>& rho, const std::vector<real>& coeffs_E, 
    const std::vector<real>& coeffs_B, const config_t<real> &conf )
{
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const size_t Nspace = conf.Nx * conf.Ny * conf.Nz;

    // -------------------------
    // balanced decomposition of configuration space
    // -------------------------
    size_t base = Nspace / size;
    size_t rem  = Nspace % size;

    size_t Nloc = base + (rank < rem ? 1 : 0);
    size_t l0   = base * rank + std::min((size_t)rank, rem);
    size_t lend = l0 + Nloc;

    // -------------------------
    // MPI-parallel configuration loop
    // -------------------------
    for(size_t l = l0; l < lend; l++)
    {
        size_t iz   = l   / (conf.Nx * conf.Ny);
        size_t tmp  = l   % (conf.Nx * conf.Ny);
        size_t iy   = tmp / conf.Nx;
        size_t ix   = tmp % conf.Nx;
    
        real x = conf.x_min + ix*conf.dx; 
        real y = conf.y_min + iy*conf.dy; 
        real z = conf.z_min + iz*conf.dz; 

        real sum = 0;
        #pragma omp parallel for collapse(3) reduction(+:sum)
        for(size_t iu = 0; iu < conf.Nu; iu++)
        for(size_t iv = 0; iv < conf.Nv; iv++)
        for(size_t iw = 0; iw < conf.Nw; iw++){
            real u = conf.u_min + (iu + 0.5) * conf.du;
            real v = conf.v_min + (iv + 0.5) * conf.dv;
            real w = conf.w_min + (iw + 0.5) * conf.dw;

            //real f = eval_f_lie_EBf<real,order>(n, x, y, z, u, v, w, coeffs_E, coeffs_B, conf);

            real f = eval_f_lie_EBf_HB_Strang_split<real,order>(n, x, y, z, u, v, w, coeffs_E, coeffs_B, conf);

            sum += f;
        }
        rho[l] = conf.q * sum * conf.du * conf.dv * conf.dw;
    }
}



template <typename real, size_t order, bool single_species = true>
void eval_j_hat(size_t n, std::vector<real>& j_hat, const std::vector<real>& coeffs_E, 
    const std::vector<real>& coeffs_B, const std::vector<real>& coeffs_j_hat, const config_t<real> &conf )
{
    #pragma omp parallel for
    for(size_t l = 0; l < conf.Nx*conf.Ny*conf.Nz; l++){
        
        size_t iz   = l   / (conf.Nx * conf.Ny);
        size_t tmp  = l   % (conf.Nx * conf.Ny);
        size_t iy   = tmp / conf.Nx;
        size_t ix   = tmp % conf.Nx;
    
        real x = conf.x_min + ix*conf.dx; 
        real y = conf.y_min + iy*conf.dy; 
        real z = conf.z_min + iz*conf.dz; 

        real sum0 = 0, sum1 = 0, sum2 = 0;
        #pragma omp parallel for collapse(3) reduction(+:sum0,sum1,sum2)
        for(size_t iu = 0; iu < conf.Nu; iu++)
        for(size_t iv = 0; iv < conf.Nv; iv++)
        for(size_t iw = 0; iw < conf.Nw; iw++){
            real u = conf.u_min + (iu + 0.5) * conf.du;
            real v = conf.v_min + (iv + 0.5) * conf.dv;
            real w = conf.w_min + (iw + 0.5) * conf.dw;

            real f_half = eval_f_lie_fBE<real,order,single_species>(n, x - 0.5*conf.dt*u, y - 0.5*conf.dt*v, z - 0.5*conf.dt*w, 
                                                        u, v, w, coeffs_E, coeffs_B, coeffs_j_hat, conf );

            sum0 += u * f_half;
            sum1 += v * f_half;
            sum2 += w * f_half;
        }
        j_hat[l] = sum0 * conf.du * conf.dv * conf.dw;
        j_hat[l + conf.Nx*conf.Ny*conf.Nz] = sum1 * conf.du * conf.dv * conf.dw;
        j_hat[l + 2*conf.Nx*conf.Ny*conf.Nz] = sum2 * conf.du * conf.dv * conf.dw;
    }
}

template <typename real, size_t order, bool single_species = true>
void eval_rho_fBE(size_t n, std::vector<real>& rho, const std::vector<real>& coeffs_E, 
    const std::vector<real>& coeffs_B, const std::vector<real>& coeffs_j_hat, 
    const config_t<real> &conf )
{
    #pragma omp parallel for
    for(size_t l = 0; l < conf.Nx*conf.Ny*conf.Nz; l++){
        
        size_t iz   = l   / (conf.Nx * conf.Ny);
        size_t tmp  = l   % (conf.Nx * conf.Ny);
        size_t iy   = tmp / conf.Nx;
        size_t ix   = tmp % conf.Nx;
    
        real x = conf.x_min + ix*conf.dx; 
        real y = conf.y_min + iy*conf.dy; 
        real z = conf.z_min + iz*conf.dz; 

        real sum0 = 0;
        #pragma omp parallel for collapse(3) reduction(+:sum0)
        for(size_t iu = 0; iu < conf.Nu; iu++)
        for(size_t iv = 0; iv < conf.Nv; iv++)
        for(size_t iw = 0; iw < conf.Nw; iw++){
            real u = conf.u_min + (iu + 0.5) * conf.du;
            real v = conf.v_min + (iv + 0.5) * conf.dv;
            real w = conf.w_min + (iw + 0.5) * conf.dw;

            real f = eval_f_lie_fBE<real,order,single_species>(n, x, y, z, u, v, w, 
                                coeffs_E, coeffs_B, coeffs_j_hat, conf );

            sum0 += f;
        }
        rho[l] = sum0 * conf.du * conf.dv * conf.dw;
    }
}

template<typename real, size_t order>
std::vector<real> sub_integral_j_hat_adaptive_trapezoidal_simpson_rule(size_t n, real x, real y, real z, const std::vector<real>& coeffs_E, 
    const std::vector<real>& coeffs_B, const std::vector<real>& coeffs_j_hat, const config_t<real> &conf,  
    real (*eval_f)( size_t n, real x, real y, real z, real u, real v, real w, const std::vector<real>& coeffs_E,
                    const std::vector<real>& coeffs_B, const std::vector<real>& coeffs_j_hat, 
                    const config_t<real>& conf ),
    real u0, real u1, real v0, real v1, real w0, real w1, real f000, real f001, real f010, real f011, 
    real f100, real f101, real f110, real f111, size_t depth)
{
    // The adaptive integration is done via a combination of Trapezoidal and Simpson rule. 
    // The splitting criteria is that the relative error between the result of the
    // Trapezoidal and Simpson rule is more than a given tolerance and the maximum
    // depth is not yet reached. 
    // In case we split we compute the subintegral in each of the 8 subdomains.
    // Note that as we are actually computing the current density, which has 3 components 
    // we are computing 3 integrals at same time. However, as the integrals are only different 
    // due to the different velocity directions weighing the integral differently, which is cancelled
    // out when considering the relative error, we can still use the same refinement for each direction.
    // But we still check the errors in each direction and refine if any of them exceeds the given 
    // tolerance to avoid missing dynamics, when e.g. one of the directions is set to be constant
    // or similar.

    real du = u1 - u0;
    real dv = v1 - v0;
    real dw = w1 - w0;

    real um = 0.5 * (u1 + u0);
    real vm = 0.5 * (v1 + v0);
    real wm = 0.5 * (w1 + w0);

    // 27 quadrature points in total 8 of which are known from before.
    // Therefore we need 19 more quadrature points here.
    real f00m = eval_f(n,x,y,z,u0,v0,wm,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    real f0m0 = eval_f(n,x,y,z,u0,vm,w0,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    real f0mm = eval_f(n,x,y,z,u0,vm,wm,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    real fm00 = eval_f(n,x,y,z,um,v0,w0,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    real fm0m = eval_f(n,x,y,z,um,v0,wm,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    real fmm0 = eval_f(n,x,y,z,um,vm,w0,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    real fmmm = eval_f(n,x,y,z,um,vm,wm,coeffs_E,coeffs_B,coeffs_j_hat,conf);

    real f01m = eval_f(n,x,y,z,u0,v1,wm,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    real f10m = eval_f(n,x,y,z,u1,v0,wm,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    real f0m1 = eval_f(n,x,y,z,u0,vm,w1,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    real f1m0 = eval_f(n,x,y,z,u1,vm,w0,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    real fm01 = eval_f(n,x,y,z,um,v0,w1,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    real fm10 = eval_f(n,x,y,z,um,v1,w0,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    
    real f11m = eval_f(n,x,y,z,u1,v1,wm,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    real f1m1 = eval_f(n,x,y,z,u1,vm,w1,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    real fm11 = eval_f(n,x,y,z,um,v1,w1,coeffs_E,coeffs_B,coeffs_j_hat,conf);

    real fmm1 = eval_f(n,x,y,z,um,vm,w1,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    real fm1m = eval_f(n,x,y,z,um,v1,wm,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    real f1mm = eval_f(n,x,y,z,u1,vm,wm,coeffs_E,coeffs_B,coeffs_j_hat,conf);
    
    real QT_u = 1.0/8.0 * du*dv*dw * ( u0*(f000 + f001 + f010 + f011) + u1*(f100 + f101 + f110 + f111));
    // Note that we have 3d Simpson rule here. Therefore:
    // -> Corners (no mid) get weight = 1.
    // -> 1 mid gets weight = 4.
    // -> 2 mid gets weight = 16.
    // -> True mid (3 mid) gets weight = 64.
    real QS_u = du*dv*dw/216.0 * (
        // u = u0 slice 
        u0 * (
             /*(0,0,0)*/   1 * f000
           + /*(0,0,m)*/   4 * f00m
           + /*(0,0,1)*/   1 * f001
      
           + /*(0,m,0)*/   4 * f0m0
           + /*(0,m,m)*/  16 * f0mm
           + /*(0,m,1)*/   4 * f0m1
      
           + /*(0,1,0)*/   1 * f010
           + /*(0,1,m)*/   4 * f01m
           + /*(0,1,1)*/   1 * f011
        )
      
        // u = um slice 
      + um * (
             /*(m,0,0)*/   4 * fm00
           + /*(m,0,m)*/  16 * fm0m
           + /*(m,0,1)*/   4 * fm01
      
           + /*(m,m,0)*/  16 * fmm0
           + /*(m,m,m)*/  64 * fmmm    // <-- this is the true “center” weight!
           + /*(m,m,1)*/  16 * fmm1
      
           + /*(m,1,0)*/   4 * fm10
           + /*(m,1,m)*/  16 * fm1m
           + /*(m,1,1)*/   4 * fm11
        )
      
        // u = u1 slice 
      + u1 * (
             /*(1,0,0)*/   1 * f100
           + /*(1,0,m)*/   4 * f10m
           + /*(1,0,1)*/   1 * f101
      
           + /*(1,m,0)*/   4 * f1m0
           + /*(1,m,m)*/  16 * f1mm
           + /*(1,m,1)*/   4 * f1m1
      
           + /*(1,1,0)*/   1 * f110
           + /*(1,1,1)*/   4 * f11m
           + /*(1,1,1)*/   1 * f111
        )
      );
      

    real QT_v = 1.0/8.0 * du*dv*dw * ( v0*(f000 + f001 + f100 + f101) + v1*(f110 + f010 + f011 + f111));
    real QS_v = du*dv*dw/216.0 * (
        // v = v0 slice 
        v0 * (
             /*(0,0,0)*/   1 * f000
           + /*(0,0,m)*/   4 * f00m
           + /*(0,0,1)*/   1 * f001
      
           + /*(m,0,0)*/   4 * fm00
           + /*(m,0,m)*/  16 * fm0m
           + /*(m,0,1)*/   4 * fm01
      
           + /*(1,0,0)*/   1 * f100
           + /*(1,0,m)*/   4 * f10m
           + /*(1,0,1)*/   1 * f101
        )
      
        // v = vm slice 
      + vm * (
             /*(0,m,0)*/   4 * f0m0
           + /*(0,m,m)*/  16 * f0mm
           + /*(0,m,1)*/   4 * f0m1
      
           + /*(m,m,0)*/  16 * fmm0
           + /*(m,m,m)*/  64 * fmmm    // center of the box
           + /*(m,m,1)*/  16 * fmm1
      
           + /*(1,m,0)*/   4 * f1m0
           + /*(1,m,m)*/  16 * f1mm
           + /*(1,m,1)*/   4 * f1m1
        )
      
        // v = v1 slice 
      + v1 * (
             /*(0,1,0)*/   1 * f010
           + /*(0,1,m)*/   4 * f01m
           + /*(0,1,1)*/   1 * f011
      
           + /*(m,1,0)*/   4 * fm10
           + /*(m,1,m)*/  16 * fm1m
           + /*(m,1,1)*/   4 * fm11
      
           + /*(1,1,0)*/   1 * f110
           + /*(1,1,m)*/   4 * f11m
           + /*(1,1,1)*/   1 * f111
        )
      ); 
      
    real QT_w = 1.0/8.0 * du*dv*dw * ( w0*(f000 + f100 + f110 + f010) + w1*( f011 + f111 + f001 + f101));
    real QS_w = du*dv*dw/216.0 * (
        // w = w0 slice (k=0, w_k=1)
        w0 * (
             /*(0,0,0)*/   1 * f000
           + /*(0,m,0)*/   4 * f0m0
           + /*(0,1,0)*/   1 * f010
      
           + /*(m,0,0)*/   4 * fm00
           + /*(m,m,0)*/  16 * fmm0
           + /*(m,1,0)*/   4 * fm10
      
           + /*(1,0,0)*/   1 * f100
           + /*(1,m,0)*/   4 * f1m0
           + /*(1,1,0)*/   1 * f110
        )
      
        // w = wm slice (k=1, w_k=4)
      + wm * (
             /*(0,0,m)*/   4 * f00m
           + /*(0,m,m)*/  16 * f0mm
           + /*(0,1,m)*/   4 * f01m
      
           + /*(m,0,m)*/  16 * fm0m
           + /*(m,m,m)*/  64 * fmmm    // true center
           + /*(m,1,m)*/  16 * fm1m
      
           + /*(1,0,m)*/   4 * f10m
           + /*(1,m,m)*/  16 * f1mm
           + /*(1,1,m)*/   4 * f11m
        )
      
        // w = w1 slice (k=2, w_k=1)
      + w1 * (
             /*(0,0,1)*/   1 * f001
           + /*(0,m,1)*/   4 * f0m1
           + /*(0,1,1)*/   1 * f011
      
           + /*(m,0,1)*/   4 * fm01
           + /*(m,m,1)*/  16 * fmm1
           + /*(m,1,1)*/   4 * fm11
      
           + /*(1,0,1)*/   1 * f101
           + /*(1,m,1)*/   4 * f1m1
           + /*(1,1,1)*/   1 * f111
        )
      );      

    real error_j_u = std::abs(QT_u - QS_u) / std::abs(QS_u);
    real error_j_v = std::abs(QT_v - QS_v) / std::abs(QS_v);
    real error_j_w = std::abs(QT_w - QS_w) / std::abs(QS_w);

    bool tol_crit_violated = (error_j_u > conf.tol_refinement) || (error_j_v > conf.tol_refinement) || (error_j_w > conf.tol_refinement);
    bool max_depth_crit_satisfied = (depth < conf.max_depth_refinement);

    if(tol_crit_violated && max_depth_crit_satisfied){
        std::vector<real> sub_int_000 = sub_integral_j_hat_adaptive_trapezoidal_simpson_rule<real,order>(
            n,x,y,z,coeffs_E,coeffs_B,coeffs_j_hat,conf,eval_f,
            u0,um,v0,vm,w0,wm,
            f000,f00m, // (u0,v0,wo)    (u0,v0,wm)
            f0m0,f0mm, // (u0,vm,wo)    (u0,vm,wm)
            fm00,fm0m, // (um,v0,wo)    (um,v0,wm)
            fmm0,fmmm, // (um,vm,wo)    (um,vm,wm)
            depth+1
        );
        std::vector<real> sub_int_001 = sub_integral_j_hat_adaptive_trapezoidal_simpson_rule<real,order>(n,x,y,z,coeffs_E,coeffs_B,coeffs_j_hat,conf,eval_f,
            u0,um,v0,vm,wm,w1,
            f00m,f001, // (u0,v0,wm)    (u0,v0,w1)
            f0mm,f0m1, // (u0,vm,wm)    (u0,vm,w1)
            fm0m,fm01, // (um,v0,wm)    (um,vm,w1)
            fmmm,fmm1, // (um,vm,wm)    (um,vm,w1)
            depth+1
        );
        std::vector<real> sub_int_010 = sub_integral_j_hat_adaptive_trapezoidal_simpson_rule<real,order>(
            n,x,y,z,coeffs_E,coeffs_B,coeffs_j_hat,conf,eval_f,
            u0,um,vm,v1,w0,wm,
            f0m0,f0mm, // (u0,vm,wo)    (u0,vm,wm)
            f010,f01m, // (u0,v1,wo)    (u0,v1,wm)
            fmm0,fmmm, // (um,vm,wo)    (um,vm,wm)
            fm10,fm1m, // (um,v1,wo)    (um,v1,wm)
            depth+1
        );
        std::vector<real> sub_int_011 = sub_integral_j_hat_adaptive_trapezoidal_simpson_rule<real,order>(
            n,x,y,z,coeffs_E,coeffs_B,coeffs_j_hat,conf,eval_f,
            u0,um,vm,v1,wm,w1,
            f0mm,f0m1, // (u0,vm,wm)    (u0,vm,w1)
            f01m,f011, // (u0,v1,wm)    (u0,v1,w1)
            fmmm,fmm1, // (um,vm,wm)    (um,vm,w1)
            fm1m,fm11, // (um,v1,wm)    (um,v1,w1)
            depth+1
        );
        std::vector<real> sub_int_100 = sub_integral_j_hat_adaptive_trapezoidal_simpson_rule<real,order>(
            n,x,y,z,coeffs_E,coeffs_B,coeffs_j_hat,conf,eval_f,
            um,u1,v0,vm,w0,wm,
            fm00,fm0m, // (um,v0,wo)    (um,v0,wm)
            fmm0,fmmm, // (um,vm,wo)    (um,vm,wm)
            f100,f10m, // (u1,v0,wo)    (u1,v0,wm)
            f1m0,f1mm, // (u1,vm,wo)    (u1,vm,wm)
            depth+1
        );
        std::vector<real> sub_int_101 = sub_integral_j_hat_adaptive_trapezoidal_simpson_rule<real,order>(
            n,x,y,z,coeffs_E,coeffs_B,coeffs_j_hat,conf,eval_f,
            um,u1,v0,vm,wm,w1,
            fm0m,fm01, // (um,v0,wm)    (um,v0,w1)
            fmmm,fmm1, // (um,vm,wm)    (um,vm,w1)
            f10m,f101, // (u1,v0,wm)    (u1,v0,w1)
            f1mm,f1m1, // (u1,vm,wm)    (u1,vm,w1)
            depth+1
        );
        std::vector<real> sub_int_110 = sub_integral_j_hat_adaptive_trapezoidal_simpson_rule<real,order>(
            n,x,y,z,coeffs_E,coeffs_B,coeffs_j_hat,conf,eval_f,
            um,u1,vm,v1,w0,wm,
            fmm0,fmmm, // (um,vm,wo)    (um,vm,wm)
            fm10,fm1m, // (um,v1,wo)    (um,v1,wm)
            f1m0,f1mm, // (u1,vm,wo)    (u1,vm,wm)
            f110,f11m, // (u1,v1,wo)    (u1,v1,wm)
            depth+1
        );
        std::vector<real> sub_int_111 = sub_integral_j_hat_adaptive_trapezoidal_simpson_rule<real,order>(
            n,x,y,z,coeffs_E,coeffs_B,coeffs_j_hat,conf,eval_f,
            um,u1,vm,v1,wm,w1,
            fmmm,fmm1, // (um,vm,wm)    (um,vm,w1)
            fm1m,fm11, // (um,v1,wm)    (um,v1,w1)
            f1mm,f1m1, // (u1,vm,wm)    (u1,vm,w1)
            f11m,f111, // (u1,v1,wm)    (u1,v1,w1)
            depth+1
        );


        return {
            sub_int_000[0] + sub_int_001[0] + sub_int_010[0] + sub_int_011[0] + sub_int_100[0] + sub_int_101[0] + sub_int_110[0] + sub_int_111[0],
            sub_int_000[1] + sub_int_001[1] + sub_int_010[1] + sub_int_011[1] + sub_int_100[1] + sub_int_101[1] + sub_int_110[1] + sub_int_111[1],
            sub_int_000[2] + sub_int_001[2] + sub_int_010[2] + sub_int_011[2] + sub_int_100[2] + sub_int_101[2] + sub_int_110[2] + sub_int_111[2]
        };
    } else {
        return {QS_u, QS_v, QS_w};
    }
}

template <typename real, size_t order, bool single_species = true>
real eval_f_lie_fBE_shifted(size_t n, real x, real y, real z,
    real u, real v, real w, const std::vector<real>& coeffs_E,
    const std::vector<real>& coeffs_B, const std::vector<real>& coeffs_j_hat,
    const config_t<real>& conf)
{
    return eval_f_lie_fBE<real,order,single_species>(n, x - 0.5*conf.dt*u, y - 0.5*conf.dt*v, z - 0.5*conf.dt*w, 
        u, v, w, coeffs_E, coeffs_B, coeffs_j_hat, conf );
}

template <typename real, size_t order, bool single_species = true>
void eval_j_hat_adaptive(size_t n, std::vector<real>& j_hat, const std::vector<real>& coeffs_E, 
            const std::vector<real>& coeffs_B, const std::vector<real>& coeffs_j_hat, const config_t<real> &conf
            /*, std::vector<real>& velocity_boundary, const std::vector<size_t>& n_q_init */)
{
    // In its current form I haven't implemented tracking of the velocity support yet. 
    // There were some issues with it in the previous version (see electro static multi species 
    // branch). For now the (Nu, Nv, Nw) and (du, dv, dw) are the minimal velocity space grid
    // from the adaptive integration starts.
    //
    // Right now I pass a ton of parameters. Even if most of them (especially the large type ones) are 
    // const refs, I think it would be good to define an object which stores all of these coefficients 
    // vectors etc to pass around. This would reduce the function signature and thereby may improve 
    // performance as well.

    #pragma omp parallel for
    for(size_t l = 0; l < conf.Nx*conf.Ny*conf.Nz; l++){
        
        size_t iz   = l   / (conf.Nx * conf.Ny);
        size_t tmp  = l   % (conf.Nx * conf.Ny);
        size_t iy   = tmp / conf.Nx;
        size_t ix   = tmp % conf.Nx;
    
        real x = conf.x_min + ix*conf.dx; 
        real y = conf.y_min + iy*conf.dy; 
        real z = conf.z_min + iz*conf.dz; 

        real sum0 = 0, sum1 = 0, sum2 = 0;
        #pragma omp parallel for collapse(3) reduction(+:sum0,sum1,sum2)
        for(size_t iu = 0; iu < conf.Nu; iu++)
        for(size_t iv = 0; iv < conf.Nv; iv++)
        for(size_t iw = 0; iw < conf.Nw; iw++){
            // The offset in velocity space has to be taken into account for each f evaluation (depending on (u,v,w))
            // but how to implement the offset in an efficient way?! Should I just pass the offset as an additional
            // parameter or is there some "nicer way" of doing it?
            // => The simplest solution is to define a couple custom "overloads" of eval_f to take the shift into account!

            real u0 = conf.u_min + iu*conf.du;
            real u1 = u0 + conf.du;
            real v0 = conf.v_min + iv*conf.dv;
            real v1 = v0 + conf.dv;
            real w0 = conf.w_min + iw*conf.dw;
            real w1 = w0 + conf.dw;

            real f000 = eval_f_lie_fBE_shifted<real,order,single_species>(n,x,y,z,u0,v0,w0,coeffs_E,coeffs_B,coeffs_j_hat,conf);
            real f001 = eval_f_lie_fBE_shifted<real,order,single_species>(n,x,y,z,u0,v0,w1,coeffs_E,coeffs_B,coeffs_j_hat,conf);
            real f010 = eval_f_lie_fBE_shifted<real,order,single_species>(n,x,y,z,u0,v1,w0,coeffs_E,coeffs_B,coeffs_j_hat,conf); 
            real f011 = eval_f_lie_fBE_shifted<real,order,single_species>(n,x,y,z,u0,v1,w1,coeffs_E,coeffs_B,coeffs_j_hat,conf); 
            real f100 = eval_f_lie_fBE_shifted<real,order,single_species>(n,x,y,z,u1,v0,w0,coeffs_E,coeffs_B,coeffs_j_hat,conf); 
            real f101 = eval_f_lie_fBE_shifted<real,order,single_species>(n,x,y,z,u1,v0,w1,coeffs_E,coeffs_B,coeffs_j_hat,conf); 
            real f110 = eval_f_lie_fBE_shifted<real,order,single_species>(n,x,y,z,u1,v1,w0,coeffs_E,coeffs_B,coeffs_j_hat,conf); 
            real f111 = eval_f_lie_fBE_shifted<real,order,single_species>(n,x,y,z,u1,v1,w1,coeffs_E,coeffs_B,coeffs_j_hat,conf);
            
            std::vector<real> j_loc = sub_integral_j_hat_adaptive_trapezoidal_simpson_rule<real,order>(n,x,y,z,coeffs_E,coeffs_B,coeffs_j_hat,
                                        conf, &(eval_f_lie_fBE_shifted<real,order,single_species>), u0, u1, v0, v1, w0, w1, f000, f001, f010, f011,
                                    f100, f101, f110, f111, 1);

            sum0 += j_loc[0];
            sum1 += j_loc[1];
            sum2 += j_loc[2];
        }
        j_hat[l] = sum0;
        j_hat[l + conf.Nx*conf.Ny*conf.Nz] = sum1;
        j_hat[l + 2*conf.Nx*conf.Ny*conf.Nz] = sum2;
    }

}


template <typename real, size_t order, bool single_species = true>
void eval_j_hat_adaptive_mpi(size_t n, std::vector<real>& j_hat, const std::vector<real>& coeffs_E, 
            const std::vector<real>& coeffs_B, const std::vector<real>& coeffs_j_hat, const config_t<real> &conf)
{
    // In its current form I haven't implemented tracking of the velocity support yet. 
    // There were some issues with it in the previous version (see electro static multi species 
    // branch). For now the (Nu, Nv, Nw) and (du, dv, dw) are the minimal velocity space grid
    // from the adaptive integration starts.
    //
    // Right now I pass a ton of parameters. Even if most of them (especially the large type ones) are 
    // const refs, I think it would be good to define an object which stores all of these coefficients 
    // vectors etc to pass around. This would reduce the function signature and thereby may improve 
    // performance as well.

    // MPI parallelization only over spatial degrees of freedom for simplicity. 
    // OpenMP parallelization for velocity degrees of freedom.

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    size_t Ncells = conf.Nx * conf.Ny * conf.Nz;
    size_t chunk_size = Ncells / size;
    size_t remainder = Ncells % size;

    // Assign each rank a block of indices in the flattened space
    size_t start_idx = rank * chunk_size + std::min(static_cast<size_t>(rank), remainder);
    size_t end_idx = start_idx + chunk_size + (rank < remainder ? 1 : 0);

    size_t local_N = end_idx - start_idx;

    std::vector<real> j_hat_local(3 * local_N, 0.0);

    //#pragma omp parallel for
    for(size_t k = 0; k < local_N; k++){
        size_t l = start_idx + k;

        size_t iz   = l   / (conf.Nx * conf.Ny);
        size_t tmp  = l   % (conf.Nx * conf.Ny);
        size_t iy   = tmp / conf.Nx;
        size_t ix   = tmp % conf.Nx;
    
        real x = conf.x_min + ix*conf.dx; 
        real y = conf.y_min + iy*conf.dy; 
        real z = conf.z_min + iz*conf.dz; 

        real sum0 = 0, sum1 = 0, sum2 = 0;
        #pragma omp parallel for collapse(3) reduction(+:sum0,sum1,sum2)
        for(size_t iu = 0; iu < conf.Nu; iu++)
        for(size_t iv = 0; iv < conf.Nv; iv++)
        for(size_t iw = 0; iw < conf.Nw; iw++){
            // The offset in velocity space has to be taken into account for each f evaluation (depending on (u,v,w))
            // but how to implement the offset in an efficient way?! Should I just pass the offset as an additional
            // parameter or is there some "nicer way" of doing it?
            // => The simplest solution is to define a couple custom "overloads" of eval_f to take the shift into account!

            real u0 = conf.u_min + iu*conf.du;
            real u1 = u0 + conf.du;
            real v0 = conf.v_min + iv*conf.dv;
            real v1 = v0 + conf.dv;
            real w0 = conf.w_min + iw*conf.dw;
            real w1 = w0 + conf.dw;

            real f000 = eval_f_lie_fBE_shifted<real,order,single_species>(n,x,y,z,u0,v0,w0,coeffs_E,coeffs_B,coeffs_j_hat,conf);
            real f001 = eval_f_lie_fBE_shifted<real,order,single_species>(n,x,y,z,u0,v0,w1,coeffs_E,coeffs_B,coeffs_j_hat,conf);
            real f010 = eval_f_lie_fBE_shifted<real,order,single_species>(n,x,y,z,u0,v1,w0,coeffs_E,coeffs_B,coeffs_j_hat,conf); 
            real f011 = eval_f_lie_fBE_shifted<real,order,single_species>(n,x,y,z,u0,v1,w1,coeffs_E,coeffs_B,coeffs_j_hat,conf); 
            real f100 = eval_f_lie_fBE_shifted<real,order,single_species>(n,x,y,z,u1,v0,w0,coeffs_E,coeffs_B,coeffs_j_hat,conf); 
            real f101 = eval_f_lie_fBE_shifted<real,order,single_species>(n,x,y,z,u1,v0,w1,coeffs_E,coeffs_B,coeffs_j_hat,conf); 
            real f110 = eval_f_lie_fBE_shifted<real,order,single_species>(n,x,y,z,u1,v1,w0,coeffs_E,coeffs_B,coeffs_j_hat,conf); 
            real f111 = eval_f_lie_fBE_shifted<real,order,single_species>(n,x,y,z,u1,v1,w1,coeffs_E,coeffs_B,coeffs_j_hat,conf);

            std::vector<real> j_loc = sub_integral_j_hat_adaptive_trapezoidal_simpson_rule<real,order>(n,x,y,z,coeffs_E,coeffs_B,coeffs_j_hat,
                                        conf, &(eval_f_lie_fBE_shifted<real,order,single_species>), u0, u1, v0, v1, w0, w1, f000, f001, f010, f011,
                                    f100, f101, f110, f111, 1);
            sum0 += j_loc[0];
            sum1 += j_loc[1];
            sum2 += j_loc[2];
        }
        
        // write into the *local* array at [0..local_N)
        j_hat_local[      k         ] = sum0;
        j_hat_local[ local_N + k    ] = sum1;
        j_hat_local[ 2*local_N + k  ] = sum2;
    }

    // Gather global j_hat
    // Build per‑rank counts/displs for each component
    std::vector<int> rc(size), dp(size);
    for (int r = 0; r < size; ++r) {
        size_t r_start = r * chunk_size + std::min<size_t>(r, remainder);
        size_t r_N     = chunk_size + (r < remainder ? 1 : 0);
        rc[r] = static_cast<int>(r_N);
        dp[r] = static_cast<int>(r_start);
    }
    // 1) Gather j_u into j_hat[0 ..   Ncells-1]
    MPI_Gatherv(
        /* sendbuf    */ j_hat_local.data() +     0*local_N,
        /* sendcount  */         static_cast<int>(local_N),
        /* sendtype   */ MPI_DOUBLE,
        /* recvbuf    */ j_hat.data() +     0*static_cast<int>(Ncells),
        /* recvcounts */ rc.data(),
        /* displs     */ dp.data(),
        /* recvtype   */ MPI_DOUBLE,
        /* root       */           0,
        MPI_COMM_WORLD
    );

    // 2) Gather j_v into j_hat[Ncells .. 2*Ncells-1]
    MPI_Gatherv(
        j_hat_local.data() +     1*local_N,
        static_cast<int>(local_N),
        MPI_DOUBLE,
        j_hat.data()     +     1*static_cast<int>(Ncells),
        rc.data(),
        dp.data(),
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    // 3) Gather j_w into j_hat[2*Ncells .. 3*Ncells-1]
    MPI_Gatherv(
        j_hat_local.data() +     2*local_N,
        static_cast<int>(local_N),
        MPI_DOUBLE,
        j_hat.data()     +     2*static_cast<int>(Ncells),
        rc.data(),
        dp.data(),
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

}


}

}

#endif

