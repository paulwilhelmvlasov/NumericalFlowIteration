#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <limits>
#include <initializer_list>
#include <map>
#include <mpi.h>

#include <armadillo>

#include <nufi/particle_restart.hpp>
#include <nufi/config.hpp>
#include <nufi/fields.hpp>
#include <nufi/Maxwell.hpp>
#include <nufi/poisson.hpp>
#include <nufi/random.hpp>
#include <nufi/rho.hpp>
#include <nufi/stopwatch.hpp>

// Select the benchmark here, or override with -DNUFI_USE_GEM=1.
#ifndef NUFI_USE_GEM
#define NUFI_USE_GEM 0
#endif

namespace nufi {

// Non-relativistic electron-positron double Harris sheet in NuFI units.
namespace pair_double_harris
{

const double Lx = 20.5;
const double Ly = 41.0;
const double a = 1;
const double n0 = 3.125;        // Harris peak number density per species, per sheet
const double nb = 0.0;      // Stationary background number density per species
const double vth = std::sqrt(0.02);    // Standard deviation of each velocity component
const double T = vth*vth;  // m = 1
const double Bpeak = std::sqrt(4*n0*T); // mu0 = 1; total Harris pressure = 2*n0*T
const double drift = Bpeak/(2*n0*a);    // |jz| = 2*n0*drift = |d_y Bx|
const double perturbation = 0.01;   // ECSIM magnetic perturbation

inline double sheet(double y, double centre) noexcept
{
    const double c = std::cosh((y-centre)/a);
    return 1/(c*c);
}

inline double maxwellian(double v, double mean = 0) noexcept
{
    const double z = (v-mean)/vth;
    return std::exp(-0.5*z*z)/(std::sqrt(2*M_PI)*vth);
}

double f0_electron(double x, double y, double u, double v, double w) noexcept
{
    const double h1 = sheet(y,0.25*Ly);
    const double h2 = sheet(y,0.75*Ly);
    return maxwellian(u)*maxwellian(v) *
        (nb*maxwellian(w) + n0*h1*maxwellian(w,+drift) + n0*h2*maxwellian(w,-drift));
}

double f0_positron(double x, double y, double u, double v, double w) noexcept
{
    const double h1 = sheet(y,0.25*Ly);
    const double h2 = sheet(y,0.75*Ly);
    return maxwellian(u)*maxwellian(v) *
        (nb*maxwellian(w) + n0*h1*maxwellian(w,-drift) + n0*h2*maxwellian(w,+drift));
}

template<typename real>
arma::Col<real> E0(real x, real y, real z)
{
    return arma::Col<real>({0,0,0});
}

template<typename real>
arma::Col<real> B0(real x, real y, real z)
{
    const real kx = 2*M_PI/Lx;
    const real ky = 2*M_PI/Ly;
    const real bx = Bpeak*(std::tanh((y-0.25*Ly)/a) - std::tanh((y-0.75*Ly)/a) - 1)
                  + perturbation*Bpeak*(ky/kx)*std::cos(kx*x)*std::cos(ky*y);
    const real by = perturbation*Bpeak*std::sin(kx*x)*std::sin(ky*y);
    return arma::Col<real>({bx,by,0});
}

// Configuration values for the common driver.
const double m_e = 1, m_i = 1;
const double vth_e = vth, vth_i = vth;
const double velocity_max_e = 6*vth, velocity_max_i = 6*vth;
const double t_final = 1000;
const size_t Nx = 16, Ny = 64;

inline double maxwellian(double v, double, double mean) noexcept
{
    return maxwellian(v,mean); // Both species use the original pair-plasma vth.
}

inline double f0_ion(double x, double y, double u, double v, double w) noexcept
{
    return f0_positron(x,y,u,v,w);
}

} // namespace pair_double_harris


// GEM parameters in NuFI units (c = epsilon0 = mu0 = 1, |q| = 1).
// Two copies of the single Harris sheet, with opposite currents and periodic y.
namespace gem_double_harris
{

const double m_e = 1;
const double m_i = 25;
const double n0 = 1;                     // Harris density per species, per sheet
const double nb = 0.2*n0;
const double di = std::sqrt(m_i/n0);
const double de = std::sqrt(m_e/n0);
const double vA = 1.0/20;                // Ion Alfven speed; c/vA = 20
const double Bpeak = vA*std::sqrt(m_i*n0);
const double Omega_ci = Bpeak/m_i;
const double Lx = 25.6*di;
const double Ly = 2*12.8*di;             // Double the transverse GEM domain
const double a = 0.5*di;
const double Ti_Te = 5;
const double T_e = Bpeak*Bpeak/(2*n0*(1+Ti_Te));
const double T_i = Ti_Te*T_e;
const double vth_e = std::sqrt(T_e/m_e);
const double vth_i = std::sqrt(T_i/m_i);
const double drift_e = 2*T_e/(Bpeak*a);
const double drift_i = 2*T_i/(Bpeak*a);
const double psi0 = 0.1*Bpeak*di;        // GEM magnetic flux amplitude
const double t_final = 40/Omega_ci;

inline double sheet(double y, double centre) noexcept
{
    const double c = std::cosh((y-centre)/a);
    return 1/(c*c);
}

inline double maxwellian(double v, double vth, double mean = 0) noexcept
{
    const double z = (v-mean)/vth;
    return std::exp(-0.5*z*z)/(std::sqrt(2*M_PI)*vth);
}

double f0_electron(double x, double y, double u, double v, double w) noexcept
{
    const double h1 = sheet(y,0.25*Ly);
    const double h2 = sheet(y,0.75*Ly);
    return maxwellian(u,vth_e)*maxwellian(v,vth_e) *
        (nb*maxwellian(w,vth_e) + n0*h1*maxwellian(w,vth_e,+drift_e)
                               + n0*h2*maxwellian(w,vth_e,-drift_e));
}

double f0_ion(double x, double y, double u, double v, double w) noexcept
{
    const double h1 = sheet(y,0.25*Ly);
    const double h2 = sheet(y,0.75*Ly);
    return maxwellian(u,vth_i)*maxwellian(v,vth_i) *
        (nb*maxwellian(w,vth_i) + n0*h1*maxwellian(w,vth_i,-drift_i)
                               + n0*h2*maxwellian(w,vth_i,+drift_i));
}

template<typename real>
arma::Col<real> E0(real x, real y, real z)
{
    return arma::Col<real>({0,0,0});
}

template<typename real>
arma::Col<real> B0(real x, real y, real z)
{
    const real kx = 2*M_PI/Lx, ky = 2*M_PI/Ly;
    // delta A_z = psi0*cos(kx*(x-Lx/2))*sin(ky*y).
    // Opposite perturbations on the two sheets, with X-points at x=Lx/2.
    const real phase = kx*(x-0.5*Lx);
    const real bx = Bpeak*(std::tanh((y-0.25*Ly)/a) - std::tanh((y-0.75*Ly)/a) - 1)
                  + psi0*ky*std::cos(phase)*std::cos(ky*y);
    const real by = psi0*kx*std::sin(phase)*std::sin(ky*y);
    return arma::Col<real>({bx,by,0});
}

// Velocity boxes from Allmann-Rahn et al. (2022), in c=1 units.
const double velocity_max_e = 10*vA, velocity_max_i = 5*vA;
// Coarse starting resolution; 256x256 gives dx=dy=0.5 de.
const size_t Nx = 128, Ny = 128;

} // namespace gem_double_harris


namespace dim2 {

// Default: original pair-plasma setup. Compile with -DNUFI_USE_GEM=1 for GEM.
#if NUFI_USE_GEM
namespace initial_conditions = gem_double_harris;
#else
namespace initial_conditions = pair_double_harris;
#endif

const double Lx = initial_conditions::Lx;
const double xmin = 0;
const double xmax = Lx;
const double Ly = initial_conditions::Ly;
const double ymin = 0;
const double ymax = Ly;

const double umin_e = -initial_conditions::velocity_max_e, umax_e = initial_conditions::velocity_max_e;
const double vmin_e = umin_e, vmax_e = umax_e;
const double wmin_e = umin_e, wmax_e = umax_e;

const double umin_i = -initial_conditions::velocity_max_i, umax_i = initial_conditions::velocity_max_i;
const double vmin_i = umin_i, vmax_i = umax_i;
const double wmin_i = umin_i, wmax_i = umax_i;

// Electrons and ions share the spatial grid. Velocity quadrature and particle
// sampling are independent; particle spatial sampling defaults to the field grid.
size_t Nx = 16, Ny = 64;
size_t Nu_e = 12, Nv_e = 12, Nw_e = 12;
size_t Nu_i = 12, Nv_i = 12, Nw_i = 12;
size_t steps_per_1 = 20;
double dt = 1.0/steps_per_1;
size_t Nt = std::llround(initial_conditions::t_final/dt);

size_t nt_restart = 5;
size_t np_x = Nx, np_y = Ny;
size_t np_u = 8, np_v = 8, np_w = 8;
double particle_relative_density_cutoff = 1e-3;
std::array<int,3> mpi_dims={0,0,0};
double halo_epsilon=0.5;

void print_simulation_help()
{
    std::cout << R"(Simulation options (all optional):
  --nt_per_step N              Steps per unit physical time [20], dt = 1/N
  --Nt_final N                 Total number of time steps
  --t_final T                  Physical final time [benchmark default]
                               Use either --Nt_final or --t_final
  --Nx N --Ny N                Shared spatial field grid [16, 64]
  --Nu N --Nv N --Nw N          Velocity quadrature for both species [12 each]
  --Nu_e N --Nv_e N --Nw_e N    Electron-specific quadrature overrides
  --Nu_i N --Nv_i N --Nw_i N    Ion-specific quadrature overrides
  --nt_restart N               Restart stride in time steps [5]
  --restart_stride N           Alias for --nt_restart
  --np_x N --np_y N            Particle spatial sampling [Nx, Ny]
  --np_u N --np_v N --np_w N    Particle velocity sampling [8 each, both species]
  --cutoff X                   Relative initial spatial density cutoff [1e-3]
  --mpi_u N --mpi_v N --mpi_w N Cartesian MPI grid (unspecified dimensions automatic)
  --epsilon X                  Relative field forecast margin [0.5], factor = 1 + epsilon
  --help                       Show this help
Existing --current and --f postprocessing modes are unchanged.
)";
}

void parse_simulation_parameters(int argc, char** argv)
{
    std::map<std::string,std::string> options;
    for (int i=1; i<argc; ++i) {
        const std::string key=argv[i];
        if (key.rfind("--",0)!=0 || i+1==argc)
            throw std::invalid_argument("Expected --option value: "+key);
        if (!options.emplace(key,argv[++i]).second)
            throw std::invalid_argument("Repeated option: "+key);
    }

    auto integer=[&](const std::string& key,size_t& value) {
        auto it=options.find(key);
        if (it==options.end()) return false;
        const auto& str=it->second;
        if (str.empty() || str.find_first_not_of("0123456789")!=std::string::npos)
            throw std::invalid_argument("Expected a positive integer for "+key);
        const auto n=std::stoull(str);
        if (!n || n>std::numeric_limits<size_t>::max())
            throw std::invalid_argument("Invalid positive integer for "+key);
        value=size_t(n);
        options.erase(it);
        return true;
    };
    auto number=[&](const std::string& key,double& value) {
        auto it=options.find(key);
        if (it==options.end()) return false;
        size_t pos=0;
        const double x=std::stod(it->second,&pos);
        if (pos!=it->second.size() || !std::isfinite(x))
            throw std::invalid_argument("Invalid real number for "+key);
        value=x;
        options.erase(it);
        return true;
    };

    integer("--nt_per_step",steps_per_1);
    dt=1.0/steps_per_1;
    double t_final=initial_conditions::t_final;
    const bool has_steps=integer("--Nt_final",Nt);
    const bool has_time=number("--t_final",t_final);
    if (has_steps && has_time)
        throw std::invalid_argument("Use either --Nt_final or --t_final, not both.");
    if (!has_steps) {
        const double n=t_final/dt;
        if (!(n>=0.5) || n>=double(std::numeric_limits<long long>::max()))
            throw std::invalid_argument("Final time must give a positive, representable number of steps.");
        Nt=size_t(std::llround(n));
    }

    integer("--Nx",Nx); integer("--Ny",Ny);
    integer("--Nu",Nu_e); Nu_i=Nu_e;
    integer("--Nv",Nv_e); Nv_i=Nv_e;
    integer("--Nw",Nw_e); Nw_i=Nw_e;
    integer("--Nu_e",Nu_e); integer("--Nv_e",Nv_e); integer("--Nw_e",Nw_e);
    integer("--Nu_i",Nu_i); integer("--Nv_i",Nv_i); integer("--Nw_i",Nw_i);

    const bool has_restart=integer("--nt_restart",nt_restart);
    if (integer("--restart_stride",nt_restart) && has_restart)
        throw std::invalid_argument("Use only one restart stride option.");
    np_x=Nx; np_y=Ny;
    integer("--np_x",np_x); integer("--np_y",np_y);
    integer("--np_u",np_u); integer("--np_v",np_v); integer("--np_w",np_w);
    number("--cutoff",particle_relative_density_cutoff);
    if (particle_relative_density_cutoff<0 || particle_relative_density_cutoff>=1)
        throw std::invalid_argument("--cutoff must be in [0,1).");
    const std::array<std::string,3> mpi_keys={"--mpi_u","--mpi_v","--mpi_w"};
    for (int a=0;a<3;++a) {
        size_t n=0;
        if (integer(mpi_keys[a],n)) {
            if (n>size_t(std::numeric_limits<int>::max())) throw std::invalid_argument("MPI grid dimension too large.");
            mpi_dims[a]=int(n);
        }
    }
    number("--epsilon",halo_epsilon);
    if (halo_epsilon<0) throw std::invalid_argument("--epsilon must be nonnegative.");
    if (!options.empty())
        throw std::invalid_argument("Unknown simulation option: "+options.begin()->first);
}

void print_simulation_parameters()
{
    std::cout << std::setprecision(16)
              << "Simulation parameters:\n"
              << "  nt_per_step=" << steps_per_1 << ", dt=" << dt
              << ", Nt_final=" << Nt << ", t_final=" << Nt*dt << '\n'
              << "  Nx=" << Nx << ", Ny=" << Ny << '\n'
              << "  Electron quadrature: " << Nu_e << 'x' << Nv_e << 'x' << Nw_e << '\n'
              << "  Ion quadrature: " << Nu_i << 'x' << Nv_i << 'x' << Nw_i << '\n'
              << "  Particle sampling (both species): " << np_x << 'x' << np_y << 'x'
              << np_u << 'x' << np_v << 'x' << np_w << '\n'
              << "  Restart stride=" << nt_restart << ", cutoff=" << particle_relative_density_cutoff
              << "\n  Cartesian halo: epsilon=" << halo_epsilon
              << ", forecast factor=" << 1+halo_epsilon
              << "\n  Requested MPI grid: " << mpi_dims[0] << 'x' << mpi_dims[1] << 'x' << mpi_dims[2]
              << " (0 = automatic)" << std::endl;
}

std::unique_ptr<nufi::restart::particle_hat_2x3v_mpi> interpolant_electron;
std::unique_ptr<nufi::restart::particle_hat_2x3v_mpi> interpolant_ion;

int mpi_rank=0;
bool root() { return mpi_rank==0; }
std::ofstream root_file(const std::string& name) {
    return root()?std::ofstream(name):std::ofstream();
}

// Nonnegative tensor-product B-splines form a partition of unity. Maxima
// of coefficient vector norms therefore bound the corresponding field norms.
using restart::field_bounds;
inline field_bounds coefficient_bounds(size_t n,size_t stride,const std::vector<double>& X,
    const std::vector<double>& Y,const std::vector<double>& Z,bool transverse=false) {
    double norm=0,a=0,b=0,c=0;
    #pragma omp parallel for reduction(max:norm,a,b,c)
    for (size_t i=n*stride;i<(n+1)*stride;++i) {
        norm=std::max(norm,std::hypot(X[i],Y[i],Z[i]));
        a=std::max(a,transverse?std::hypot(Y[i],Z[i]):std::abs(X[i]));
        b=std::max(b,transverse?std::hypot(X[i],Z[i]):std::abs(Y[i]));
        c=std::max(c,transverse?std::hypot(X[i],Y[i]):std::abs(Z[i]));
    }
    return {norm,{a,b,c}};
}

// Inflate only the forecast of future fields. The measured history remains
// unchanged and is always checked before characteristic evaluation.
inline field_bounds forecast_bounds(field_bounds b) {
    const double safety=1+halo_epsilon;
    b.norm*=safety;
    for (double& a:b.axis) a*=safety;
    return b;
}

// Replicated fields must be identical even if FFTW selects different plans
// on different MPI ranks. Rank zero is authoritative for the spline coefficients.
inline void synchronise_fields(size_t n,size_t stride,std::initializer_list<std::vector<double>*> fields) {
    for (auto* field:fields)
        for (size_t i=0; i<stride;) {
            int count=int(std::min<size_t>(stride-i,std::numeric_limits<int>::max()));
            MPI_Bcast(field->data()+n*stride+i,count,MPI_DOUBLE,0,MPI_COMM_WORLD);
            i+=count;
        }
}

// Shared bounds ensure every rank makes the same collective halo decisions.
inline void prepare_halos(const field_bounds& integrated_E,const field_bounds& integrated_B,
    const field_bounds& Ebound,const field_bounds& Bbound,double remaining_time) {
    field_bounds forecast_E=integrated_E,forecast_B=integrated_B;
    forecast_E.add(remaining_time,forecast_bounds(Ebound));
    forecast_B.add(remaining_time,forecast_bounds(Bbound));
    auto prepare=[&](auto& cloud,double mass,const char* species) {
        // All solver and diagnostic velocity quadrature points start in this box.
        const double vmax=std::hypot(std::max(std::abs(cloud.umin),std::abs(cloud.umax)),
            std::max(std::abs(cloud.vmin),std::abs(cloud.vmax)),std::max(std::abs(cloud.wmin),std::abs(cloud.wmax)));
        const double padding=1e-10*std::max(1.0,vmax);
        const auto required=restart::cartesian_displacement(vmax,1/mass,integrated_E,integrated_B,padding);
        const auto forecast=restart::cartesian_displacement(vmax,1/mass,forecast_E,forecast_B,padding);
        const auto old_halo=cloud.halo;
        cloud.ensure_halo(required,forecast);
        if (cloud.halo!=old_halo) {
            const auto c=cloud.boxes.coordinates(mpi_rank);
            const auto& b=cloud.boxes;
            const auto& h=cloud.halo;
            std::fprintf(stderr,"Halo rank %d (%s): box=[%.6g,%.6g)x[%.6g,%.6g)x[%.6g,%.6g), width=(%.6g,%.6g,%.6g), quadrature=%zu, owned=%zu, halo=%zu\n",
                mpi_rank,species,b.lower(0,c[0]),b.upper(0,c[0]),b.lower(1,c[1]),b.upper(1,c[1]),
                b.lower(2,c[2]),b.upper(2,c[2]),h[0],h[1],h[2],b.indices.size(),cloud.n_owned,cloud.particles.size()-cloud.n_owned);
        }
    };
    prepare(*interpolant_electron,initial_conditions::m_e,"e");
    prepare(*interpolant_ion,initial_conditions::m_i,"i");
}

double eval_f_electron_with_interpolant(double x, double y, double u, double v, double w)
{
    return interpolant_electron->eval(x,y,u,v,w);
}

double eval_f_ion_with_interpolant(double x, double y, double u, double v, double w)
{
    return interpolant_ion->eval(x,y,u,v,w);
}

// Four-dimensional marginal for the config_t constructor; the active
// distribution and all field moments use f0_2x3v below.
inline double f0(double x,double y,double u,double v) noexcept {
    const double rho=initial_conditions::nb+initial_conditions::n0*(
        initial_conditions::sheet(y,0.25*Ly)+initial_conditions::sheet(y,0.75*Ly));
    return rho*initial_conditions::maxwellian(u,initial_conditions::vth_e,0)*
               initial_conditions::maxwellian(v,initial_conditions::vth_e,0);
}

inline double f0_i(double x,double y,double u,double v) noexcept {
    const double rho=initial_conditions::nb+initial_conditions::n0*(
        initial_conditions::sheet(y,0.25*Ly)+initial_conditions::sheet(y,0.75*Ly));
    return rho*initial_conditions::maxwellian(u,initial_conditions::vth_i,0)*
               initial_conditions::maxwellian(v,initial_conditions::vth_i,0);
}

template<typename real>
arma::Col<real> E0(real x,real y,real z) { return initial_conditions::E0(x,y,z); }

template<typename real>
arma::Col<real> B0(real x,real y,real z) { return initial_conditions::B0(x,y,z); }

template<typename real, size_t order>
void do_stats_2x3v(size_t nt, double kinetic_energy, double entropy, std::ofstream& stat_file, 
    const std::vector<real>& coeffs_Ex, const std::vector<real>& coeffs_Ey, const std::vector<real>& coeffs_Ez, 
    const std::vector<real>& coeffs_Bx, const std::vector<real>& coeffs_By, const std::vector<real>& coeffs_Bz, 
    const config_t<double>& conf, bool restarted = false, size_t n_full = 0, 
    size_t nx_plot = 128, size_t ny_plot = 128,
    bool with_plot = false)
{
    const size_t dim = 2;
    const size_t stride_x = 1;
    const size_t stride_y = stride_x*(conf.Nx + order - 1);
    const size_t stride_t = stride_y*(conf.Ny + order - 1);

    double dx_plot = (conf.x_max - conf.x_min)/nx_plot; 
    double dy_plot = (conf.y_max - conf.y_min)/ny_plot; 
    
    double electric_energy = 0;
    double magnetic_energy = 0;

    double electric_x_energy = 0;
    double electric_y_energy = 0;
    double electric_z_energy = 0;
    double magnetic_x_energy = 0;
    double magnetic_y_energy = 0;
    double magnetic_z_energy = 0;

    double magnetic_flux = 0;

    double current_time = 0;
    if(restarted){
        current_time = n_full * conf.dt;
    } else {
        current_time = nt * conf.dt;
    }

    arma::mat Ex_mat, Ey_mat, Ez_mat;
    arma::mat Bx_mat, By_mat, Bz_mat;

    if(with_plot){
        Ex_mat.resize(nx_plot,ny_plot);
        Ey_mat.resize(nx_plot,ny_plot);
        Ez_mat.resize(nx_plot,ny_plot);

        Bx_mat.resize(nx_plot,ny_plot);
        By_mat.resize(nx_plot,ny_plot);
        Bz_mat.resize(nx_plot,ny_plot);
    }

    #pragma omp parallel for reduction(+:electric_x_energy,electric_y_energy,electric_z_energy,magnetic_x_energy,magnetic_y_energy,magnetic_z_energy)
    for(size_t ix = 0; ix < nx_plot; ix++)
    for(size_t iy = 0; iy < ny_plot; iy++){
        double x = conf.x_min + (ix+0.5)*dx_plot;
        double y = conf.y_min + (iy+0.5)*dy_plot;

        double Ex = eval<real,order>(x,y,coeffs_Ex.data() + nt*stride_t,conf);
        double Ey = eval<real,order>(x,y,coeffs_Ey.data() + nt*stride_t,conf);
        double Ez = eval<real,order>(x,y,coeffs_Ez.data() + nt*stride_t,conf);

        double Bx = eval<real,order>(x,y,coeffs_Bx.data() + nt*stride_t,conf);
        double By = eval<real,order>(x,y,coeffs_By.data() + nt*stride_t,conf);
        double Bz = eval<real,order>(x,y,coeffs_Bz.data() + nt*stride_t,conf);

        electric_x_energy += Ex*Ex;
        electric_y_energy += Ey*Ey;
        electric_z_energy += Ez*Ez;

        magnetic_x_energy += Bx*Bx;
        magnetic_y_energy += By*By;
        magnetic_z_energy += Bz*Bz;

        if(with_plot){
            Ex_mat(ix,iy) = Ex;
            Ey_mat(ix,iy) = Ey;
            Ez_mat(ix,iy) = Ez;

            Bx_mat(ix,iy) = Bx;
            By_mat(ix,iy) = By;
            Bz_mat(ix,iy) = Bz;
        }
    }

    #pragma omp parallel for reduction(+:magnetic_flux)
    for(size_t ix = 0; ix < nx_plot/2; ix++){
        double x = conf.x_min + (ix+0.5)*dx_plot;
        double y = 0.25*Ly; 

        double By = eval<real,order>(x,y,coeffs_By.data() + nt*stride_t,conf);

        magnetic_flux += By;
    }

    electric_x_energy *= 0.5*dx_plot*dy_plot;
    electric_y_energy *= 0.5*dx_plot*dy_plot;
    electric_z_energy *= 0.5*dx_plot*dy_plot;
    
    magnetic_x_energy *= 0.5*dx_plot*dy_plot;
    magnetic_y_energy *= 0.5*dx_plot*dy_plot;
    magnetic_z_energy *= 0.5*dx_plot*dy_plot;

    magnetic_flux *= dx_plot;

    electric_energy = electric_x_energy + electric_y_energy + electric_z_energy;
    magnetic_energy = magnetic_x_energy + magnetic_y_energy + magnetic_z_energy;

    double total_energy = electric_energy + magnetic_energy + kinetic_energy;
    stat_file << std::fixed << std::setprecision(15) << current_time << " " 
        << electric_energy << " " << magnetic_energy  << " " 
        << kinetic_energy << " " << total_energy << " " << entropy << " "
        << electric_x_energy << " " << electric_y_energy << " " << electric_z_energy << " "
        << magnetic_x_energy << " " << magnetic_y_energy << " " << magnetic_z_energy << " "
        << magnetic_flux << std::endl;
    std::cout << current_time << " " << electric_energy << " " << magnetic_energy << std::endl;

    if(with_plot){
        std::ofstream Ex_str("Ex_" + std::to_string(current_time) + ".txt");
        Ex_str << Ex_mat;
        std::ofstream Ey_str("Ey_" + std::to_string(current_time) + ".txt");
        Ey_str << Ey_mat;
        std::ofstream Ez_str("Ez_" + std::to_string(current_time) + ".txt");
        Ez_str << Ez_mat;
        std::ofstream Bx_str("Bx_" + std::to_string(current_time) + ".txt");
        Bx_str << Bx_mat;
        std::ofstream By_str("By_" + std::to_string(current_time) + ".txt");
        By_str << By_mat;
        std::ofstream Bz_str("Bz_" + std::to_string(current_time) + ".txt");
        Bz_str << Bz_mat;
    }
}

template<typename real, size_t order>
void kinetic_energy_and_entropy_2x3v(size_t nt, std::ofstream& stat_file, 
    const std::vector<real>& coeffs_Ex, const std::vector<real>& coeffs_Ey, const std::vector<real>& coeffs_Ez, 
    const std::vector<real>& coeffs_Bx, const std::vector<real>& coeffs_By, const std::vector<real>& coeffs_Bz, 
    const config_t<double>& conf_electron, const config_t<double>& conf_ion, double& kin_energy, double& entropy, 
    bool restarted = false, size_t n_full = 0, 
    size_t nx_plot = 128, size_t ny_plot = 128, 
    size_t nu_e_plot = 128, size_t nv_e_plot = 128, size_t nw_e_plot = 128,
    size_t nu_i_plot = 128, size_t nv_i_plot = 128, size_t nw_i_plot = 128,
    bool plot_f = false, std::string name_add = "")
{
    double t = nt*dt;
    if(restarted){
        t = n_full*dt;
    }

    double dx_plot = Lx/nx_plot;
    double dy_plot = Ly/ny_plot;

    double du_e_plot = (umax_e - umin_e)/nu_e_plot;
    double dv_e_plot = (vmax_e - vmin_e)/nv_e_plot;
    double dw_e_plot = (wmax_e - wmin_e)/nw_e_plot;

    double du_i_plot = (umax_i - umin_i)/nu_i_plot;
    double dv_i_plot = (vmax_i - vmin_i)/nv_i_plot;
    double dw_i_plot = (wmax_i - wmin_i)/nw_i_plot;

    arma::mat f_values_electron;
    arma::mat f_values_ion;
    if(plot_f){
        f_values_electron.zeros(nx_plot*ny_plot,nu_e_plot*nv_e_plot*nw_e_plot);
        f_values_ion.zeros(nx_plot*ny_plot,nu_i_plot*nv_i_plot*nw_i_plot);
    }

    double kin_energy_electron = 0;
    double kin_energy_ion = 0;
    double entropy_electron = 0;
    double entropy_ion = 0;
    double l1_norm_electron = 0;
    double l1_norm_ion = 0;
    double mass_electron = 0;
    double mass_ion = 0;
    double l2_norm_electron = 0;
    double l2_norm_ion = 0;

    std::vector<std::array<size_t,3>> local_e;
    for (size_t iu=0; iu<nu_e_plot; ++iu)
    for (size_t iv=0; iv<nv_e_plot; ++iv)
    for (size_t iw=0; iw<nw_e_plot; ++iw)
        if (interpolant_electron->boxes.owns(umin_e+(iu+.5)*du_e_plot,vmin_e+(iv+.5)*dv_e_plot,wmin_e+(iw+.5)*dw_e_plot))
            local_e.push_back({iu,iv,iw});
    #pragma omp parallel for collapse(3) reduction(+:kin_energy_electron,entropy_electron,l1_norm_electron,l2_norm_electron,mass_electron)
    for(size_t ix = 0; ix < nx_plot; ix++)
    for(size_t iy = 0; iy < ny_plot; iy++)
    for(size_t a = 0; a < local_e.size(); ++a){
        const auto [iu,iv,iw]=local_e[a];
        double x = xmin + (ix + 0.5)*dx_plot;
        double y = ymin + (iy + 0.5)*dy_plot;
        double u = umin_e + (iu + 0.5)*du_e_plot;
        double v = vmin_e + (iv + 0.5)*dv_e_plot;
        double w = wmin_e + (iw + 0.5)*dw_e_plot;

        const double f_e=redux_2x3v::eval_f_nufi_ham_lie_Hf_HB_HE_2x3v<real,order>(nt,x,y,u,v,w,
            coeffs_Ex,coeffs_Ey,coeffs_Ez,coeffs_Bx,coeffs_By,coeffs_Bz,conf_electron);

        kin_energy_electron += (u*u + v*v + w*w) * f_e;
        if(f_e > 1e-16){
            entropy_electron += f_e * std::log(f_e);
        }

        mass_electron += f_e;
        l1_norm_electron += std::abs(f_e);
        l2_norm_electron += f_e*f_e;

        if(plot_f){
            f_values_electron(ix + nx_plot*iy, iu + nu_e_plot*(iv + nv_e_plot*iw)) = f_e;
        }
    }

    std::vector<std::array<size_t,3>> local_i;
    for (size_t iu=0; iu<nu_i_plot; ++iu)
    for (size_t iv=0; iv<nv_i_plot; ++iv)
    for (size_t iw=0; iw<nw_i_plot; ++iw)
        if (interpolant_ion->boxes.owns(umin_i+(iu+.5)*du_i_plot,vmin_i+(iv+.5)*dv_i_plot,wmin_i+(iw+.5)*dw_i_plot))
            local_i.push_back({iu,iv,iw});
    #pragma omp parallel for collapse(3) reduction(+:kin_energy_ion,entropy_ion,l1_norm_ion,l2_norm_ion,mass_ion)
    for(size_t ix = 0; ix < nx_plot; ix++)
    for(size_t iy = 0; iy < ny_plot; iy++)
    for(size_t a = 0; a < local_i.size(); ++a){
        const auto [iu,iv,iw]=local_i[a];
        double x = xmin + (ix + 0.5)*dx_plot;
        double y = ymin + (iy + 0.5)*dy_plot;
        double u = umin_i + (iu + 0.5)*du_i_plot;
        double v = vmin_i + (iv + 0.5)*dv_i_plot;
        double w = wmin_i + (iw + 0.5)*dw_i_plot;

        const double f_i=redux_2x3v::eval_f_nufi_ham_lie_Hf_HB_HE_2x3v<real,order>(nt,x,y,u,v,w,
            coeffs_Ex,coeffs_Ey,coeffs_Ez,coeffs_Bx,coeffs_By,coeffs_Bz,conf_ion);

        kin_energy_ion += (u*u + v*v + w*w) * f_i;
        if(f_i > 1e-16){
            entropy_ion += f_i * std::log(f_i);
        }

        mass_ion += f_i;
        l1_norm_ion += std::abs(f_i);
        l2_norm_ion += f_i*f_i;

        if(plot_f){
            f_values_ion(ix + nx_plot*iy, iu + nu_i_plot*(iv + nv_i_plot*iw)) = f_i;
        }
    }

    double sums[]={kin_energy_electron, entropy_electron, l1_norm_electron, l2_norm_electron, mass_electron, kin_energy_ion, entropy_ion, l1_norm_ion, l2_norm_ion, mass_ion};
    MPI_Allreduce(MPI_IN_PLACE,sums,10,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
    kin_energy_electron=sums[0];
    entropy_electron=sums[1];
    l1_norm_electron=sums[2];
    l2_norm_electron=sums[3];
    mass_electron=sums[4];
    kin_energy_ion=sums[5];
    entropy_ion=sums[6];
    l1_norm_ion=sums[7];
    l2_norm_ion=sums[8];
    mass_ion=sums[9];
    if (plot_f) {
        auto reduce_plot=[](arma::mat& m) {
            // Chunk to the MPI int count limit; only rank zero receives the plot.
            for (size_t i=0; i<m.n_elem;) {
                int count=int(std::min<size_t>(m.n_elem-i,std::numeric_limits<int>::max()));
                double* ptr=m.memptr()+i;
                MPI_Reduce(root()?MPI_IN_PLACE:ptr,root()?ptr:nullptr,count,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
                i+=count;
            }
        };
        reduce_plot(f_values_electron); reduce_plot(f_values_ion);
    }

    double dplot_e = dx_plot*dy_plot*du_e_plot*dv_e_plot*dw_e_plot;
    double dplot_i = dx_plot*dy_plot*du_i_plot*dv_i_plot*dw_i_plot;
    kin_energy_electron *= 0.5*conf_electron.m*dplot_e;
    kin_energy_ion *= 0.5*conf_ion.m*dplot_i;
    entropy_electron *= dplot_e;
    entropy_ion *= dplot_i;
    l1_norm_electron *= dplot_e;
    l1_norm_ion *= dplot_i;
    l2_norm_electron = std::sqrt(dplot_e*l2_norm_electron);
    l2_norm_ion = std::sqrt(dplot_i*l2_norm_ion);
    mass_electron *= dplot_e;
    mass_ion *= dplot_i;

    kin_energy = kin_energy_electron + kin_energy_ion;
    entropy = entropy_electron + entropy_ion;

    if (root()) stat_file << std::fixed << std::setprecision(15) << t << " " << kin_energy << " " 
                << kin_energy_electron << " " << kin_energy_ion << " " 
                << entropy << " " << entropy_electron << " " << entropy_ion 
                << " " << l1_norm_electron << " " << l1_norm_ion << " " 
                << l2_norm_electron << " " << l2_norm_ion << " "
                << mass_electron << " " << mass_ion 
                << std::endl;

    if(plot_f && root()){
        std::ofstream f_electron_str("f_electron_" + std::to_string(t) + name_add + ".txt");
        f_electron_str << f_values_electron;

        std::ofstream f_ion_str("f_ion_" + std::to_string(t) + name_add + ".txt");
        f_ion_str << f_values_ion;
    }
}

inline int fourier_mode_1d(size_t m, size_t N)
{
    if (m <= N / 2) return static_cast<int>(m);
    return static_cast<int>(m) - static_cast<int>(N);
}

template <size_t order>
void write_coeffs_to_disk(size_t nt_r_curr, std::ofstream& coeff_str,     
    const std::vector<double>& coeffs_Ex, const std::vector<double>& coeffs_Ey, const std::vector<double>& coeffs_Ez, 
    const std::vector<double>& coeffs_Bx, const std::vector<double>& coeffs_By, const std::vector<double>& coeffs_Bz)
{
    const size_t dim = 2;
    const size_t stride_x = 1;
    const size_t stride_y = stride_x*(Nx + order - 1);
    const size_t stride_t = stride_y*(Ny + order - 1);

    for(size_t l = 0; l < stride_t; l++){
        size_t i = nt_r_curr*stride_t + l;
        coeff_str << std::setprecision(17) << coeffs_Ex[i] << " " << coeffs_Ey[i] << " " << coeffs_Ez[i] << " "
                  << coeffs_Bx[i] << " " << coeffs_By[i] << " " << coeffs_Bz[i] << std::endl;
    }
}

// Inverse of the existing NuFI backward Lie map: drift, inverse B rotation,
// then E kick. Fields at time levels k-1 and k are stored in the interval.
// This transports each stored marker over the WHOLE interval at restart only.
template<size_t order>
void transport_restart_particles(restart::particle_hat_2x3v_mpi& cloud, size_t n,
    const std::vector<double>& cEx, const std::vector<double>& cEy, const std::vector<double>& cEz,
    const std::vector<double>& cBx, const std::vector<double>& cBy, const std::vector<double>& cBz,
    const config_t<double>& conf)
{
    const size_t stride=(conf.Nx+order-1)*(conf.Ny+order-1);
    const double dt=conf.dt, qom=conf.q/conf.m;
    cloud.transport([&](restart::particle_hat_2x3v::particle& p) {
        for (size_t k=1; k<=n; ++k) {
            p.x=restart::particle_hat_2x3v::wrap(p.x+dt*p.u,cloud.xmin,cloud.Lx);
            p.y=restart::particle_hat_2x3v::wrap(p.y+dt*p.v,cloud.ymin,cloud.Ly);
            const double bx=eval<double,order>(p.x,p.y,cBx.data()+(k-1)*stride,conf);
            const double by=eval<double,order>(p.x,p.y,cBy.data()+(k-1)*stride,conf);
            const double bz=eval<double,order>(p.x,p.y,cBz.data()+(k-1)*stride,conf);
            // The backward characteristic rotates by +dt*q/m*B. Invert it.
            const double tx=-dt*qom*bx, ty=-dt*qom*by, tz=-dt*qom*bz;
            const double theta=std::sqrt(tx*tx+ty*ty+tz*tz);
            if (theta>1e-12) {
                const double ax=tx/theta, ay=ty/theta, az=tz/theta;
                const double cx=ay*p.w-az*p.v, cy=az*p.u-ax*p.w, cz=ax*p.v-ay*p.u;
                const double dx=ay*cz-az*cy, dy=az*cx-ax*cz, dz=ax*cy-ay*cx;
                const double s=std::sin(theta), t=1-std::cos(theta);
                p.u+=s*cx+t*dx;
                p.v+=s*cy+t*dy;
                p.w+=s*cz+t*dz;
            }
            p.u+=dt*qom*eval<double,order>(p.x,p.y,cEx.data()+k*stride,conf);
            p.v+=dt*qom*eval<double,order>(p.x,p.y,cEy.data()+k*stride,conf);
            p.w+=dt*qom*eval<double,order>(p.x,p.y,cEz.data()+k*stride,conf);
        }
    });
}

template<size_t order>
void periodically_restarted_nufi_maxwell_lie_exact_fourier_integral_aligned(size_t plotting_N = 256)
{
    const size_t dim = 2;
    const size_t stride_x = 1;
    const size_t stride_y = stride_x*(Nx + order - 1);
    const size_t stride_t = stride_y*(Ny + order - 1);

    std::cout << "Start NuFI-Ham Vlasov-Maxwell-Solver with 2x3v redux." << std::endl;
    std::cout << "Double Harris: mi/me=" << initial_conditions::m_i/initial_conditions::m_e
              << ", Lx=" << Lx << ", Ly=" << Ly << ", B0=" << initial_conditions::Bpeak
              << ", t_final=" << Nt*dt << '\n';
    // Set up the electron and ion Maxwell and velocity quadrature grids.
    config_t<double> conf_electron(Nx, Ny, Nu_e, Nv_e, Nt, dt, xmin, xmax, ymin, ymax, umin_e, umax_e, vmin_e, vmax_e, &f0);
    conf_electron.Nw = Nw_e;
    conf_electron.w_min = wmin_e;
    conf_electron.w_max = wmax_e;
    conf_electron.dw = (wmax_e - wmin_e) / Nw_e;
    conf_electron.q = -1;
    conf_electron.m = initial_conditions::m_e;

    config_t<double> conf_ion(Nx, Ny, Nu_i, Nv_i, Nt, dt, xmin, xmax, ymin, ymax, umin_i, umax_i, vmin_i, vmax_i, &f0_i);
    conf_ion.Nw = Nw_i;
    conf_ion.w_min = wmin_i;
    conf_ion.w_max = wmax_i;
    conf_ion.dw = (wmax_i - wmin_i) / Nw_i;
    conf_ion.q = 1;
    conf_ion.m = initial_conditions::m_i;


    std::cout << "Init helper variables." << std::endl;
    // Field history within the current restart interval.
    std::vector<double> coeffs_Ex((nt_restart + 1) * stride_t, 0.0);
    std::vector<double> coeffs_Ey((nt_restart + 1) * stride_t, 0.0);
    std::vector<double> coeffs_Ez((nt_restart + 1) * stride_t, 0.0);
    std::vector<double> coeffs_Bx((nt_restart + 1) * stride_t, 0.0);
    std::vector<double> coeffs_By((nt_restart + 1) * stride_t, 0.0);
    std::vector<double> coeffs_Bz((nt_restart + 1) * stride_t, 0.0);

    std::vector<double> Ex(Nx*Ny, 0.0);
    std::vector<double> Ey(Nx*Ny, 0.0);
    std::vector<double> Ez(Nx*Ny, 0.0);
    std::vector<double> Bx(Nx*Ny, 0.0);
    std::vector<double> By(Nx*Ny, 0.0);
    std::vector<double> Bz(Nx*Ny, 0.0);
    std::vector<double> jx_hat(Nx*Ny, 0.0);
    std::vector<double> jy_hat(Nx*Ny, 0.0);
    std::vector<double> jz_hat(Nx*Ny, 0.0);

    std::vector<double> coeffs_phi(stride_t, 0.0);
    std::vector<double> rho(Nx*Ny, 0.0);
    std::vector<double> rho_electron(Nx*Ny, 0.0);
    std::vector<double> rho_ion(Nx*Ny, 0.0);
    std::vector<double> g(Nx*Ny, 0.0);
    poisson<double> poiss(conf_electron);

    // FFTW work arrays and plans for field update.
    fftw_complex* fft_in  = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * Nx * Ny);
    fftw_complex* fft_out = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * Nx * Ny);
    if (fft_in == nullptr || fft_out == nullptr) {
        if (fft_in  != nullptr) fftw_free(fft_in);
        if (fft_out != nullptr) fftw_free(fft_out);
        throw std::runtime_error("FFTW allocation failed in periodically_restarted_nufi_maxwell_lie_exact_fourier_integral_aligned.");
    }

    // We use row-major so it has to be (Ny,Nx) in FFTW convention.
    fftw_plan plan_fwd = fftw_plan_dft_2d(Ny,Nx, fft_in, fft_out, FFTW_FORWARD, FFTW_MEASURE);
    fftw_plan plan_bwd = fftw_plan_dft_2d(Ny,Nx, fft_out, fft_in, FFTW_BACKWARD, FFTW_MEASURE);
    if (plan_fwd == nullptr || plan_bwd == nullptr) {
        if (plan_fwd != nullptr) fftw_destroy_plan(plan_fwd);
        if (plan_bwd != nullptr) fftw_destroy_plan(plan_bwd);
        fftw_free(fft_in);
        fftw_free(fft_out);
        throw std::runtime_error("FFTW plan creation failed in periodically_restarted_nufi_maxwell_lie_exact_fourier_integral_aligned.");
    }

    std::vector<double> Ex_hat_re(Nx*Ny, 0.0), Ex_hat_im(Nx*Ny, 0.0);
    std::vector<double> Ey_hat_re(Nx*Ny, 0.0), Ey_hat_im(Nx*Ny, 0.0);
    std::vector<double> Ez_hat_re(Nx*Ny, 0.0), Ez_hat_im(Nx*Ny, 0.0);
    std::vector<double> Bx_hat_re(Nx*Ny, 0.0), Bx_hat_im(Nx*Ny, 0.0);
    std::vector<double> By_hat_re(Nx*Ny, 0.0), By_hat_im(Nx*Ny, 0.0);
    std::vector<double> Bz_hat_re(Nx*Ny, 0.0), Bz_hat_im(Nx*Ny, 0.0);
    
    std::vector<double> jx_hat_re(Nx*Ny, 0.0), jx_hat_im(Nx*Ny, 0.0);
    std::vector<double> jy_hat_re(Nx*Ny, 0.0), jy_hat_im(Nx*Ny, 0.0);
    std::vector<double> jz_hat_re(Nx*Ny, 0.0), jz_hat_im(Nx*Ny, 0.0);

    std::vector<double> jx_hat_re_electron(Nx*Ny, 0.0), jx_hat_im_electron(Nx*Ny, 0.0);
    std::vector<double> jy_hat_re_electron(Nx*Ny, 0.0), jy_hat_im_electron(Nx*Ny, 0.0);
    std::vector<double> jz_hat_re_electron(Nx*Ny, 0.0), jz_hat_im_electron(Nx*Ny, 0.0);

    std::vector<double> jx_hat_re_ion(Nx*Ny, 0.0), jx_hat_im_ion(Nx*Ny, 0.0);
    std::vector<double> jy_hat_re_ion(Nx*Ny, 0.0), jy_hat_im_ion(Nx*Ny, 0.0);
    std::vector<double> jz_hat_re_ion(Nx*Ny, 0.0), jz_hat_im_ion(Nx*Ny, 0.0);

    const double two_pi_over_Lx = 2.0 * M_PI / Lx;
    const double two_pi_over_Ly = 2.0 * M_PI / Ly;
    const double invNxNy = 1.0 / static_cast<double>(Nx*Ny);

    // Initialise weighted markers only in populated spatial cells.
    // Each marker carries f0(z)*dxdydudvdw, rescaled to exact species particle number.
    std::cout << "Initialise deterministic particle-hat representations: "
              << np_x << 'x' << np_y << 'x' << np_u << 'x' << np_v << 'x' << np_w
              << ", max markers/species = " << np_x*np_y*np_u*np_v*np_w << std::endl;
    interpolant_electron=std::make_unique<restart::particle_hat_2x3v_mpi>(xmin,xmax,ymin,ymax,
        umin_e,umax_e,vmin_e,vmax_e,wmin_e,wmax_e,np_x,np_y,np_u,np_v,np_w);
    interpolant_ion=std::make_unique<restart::particle_hat_2x3v_mpi>(xmin,xmax,ymin,ymax,
        umin_i,umax_i,vmin_i,vmax_i,wmin_i,wmax_i,np_x,np_y,np_u,np_v,np_w);
    const auto density=[](double x,double y) {
        return initial_conditions::nb + initial_conditions::n0*(
            initial_conditions::sheet(y,0.25*initial_conditions::Ly)+
            initial_conditions::sheet(y,0.75*initial_conditions::Ly));
    };
    const double reference_density=initial_conditions::nb+initial_conditions::n0;
    const auto sheet_integral=[](double yc) {
        return initial_conditions::a*(
            std::tanh((Ly-yc)/initial_conditions::a)-
            std::tanh((ymin-yc)/initial_conditions::a));
    };
    const double mass_exact=Lx*(initial_conditions::nb*Ly+initial_conditions::n0*(
        sheet_integral(0.25*Ly)+sheet_integral(0.75*Ly)));

    interpolant_electron->boxes.initialise(conf_electron,mpi_dims);
    interpolant_ion->boxes.initialise(conf_ion,mpi_dims);
    const auto dims=interpolant_electron->boxes.dims;
    std::cout << "Cartesian MPI grid: " << dims[0] << 'x' << dims[1] << 'x' << dims[2] << std::endl;
    interpolant_electron->initialise(initial_conditions::f0_electron,density,
                                    particle_relative_density_cutoff,reference_density);
    interpolant_ion->initialise(initial_conditions::f0_ion,density,
                               particle_relative_density_cutoff,reference_density);
    const double mass_before_e=interpolant_electron->mass();
    const double mass_before_i=interpolant_ion->mass();
    const double factor_e=interpolant_electron->rescale_to_mass(mass_exact);
    const double factor_i=interpolant_ion->rescale_to_mass(mass_exact);
    // Use the rescaled particle representation from t=0, not only after ntr.
    conf_electron.f0_2x3v=eval_f_electron_with_interpolant;
    conf_ion.f0_2x3v=eval_f_ion_with_interpolant;
    unsigned long long counts[]={interpolant_electron->n_owned,interpolant_ion->n_owned};
    MPI_Allreduce(MPI_IN_PLACE,counts,2,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
    const double corrected_e=interpolant_electron->mass(), corrected_i=interpolant_ion->mass();
    std::cout << std::setprecision(16)
              << "Global particle counts (e,i): " << counts[0]
              << " " << counts[1] << "\n"
              << "Exact species particle number: " << mass_exact << "\n"
              << "Before mass correction (e,i): " << mass_before_e << " " << mass_before_i << "\n"
              << "Correction factors (e,i): " << factor_e << " " << factor_i << "\n"
              << "Corrected masses (e,i): " << corrected_e
              << " " << corrected_i << '\n';

    // Compute E(0) and B(0).
    std::cout << "Compute E(0) and B(0)." << std::endl;
    #pragma omp parallel for
    for (size_t l = 0; l < Nx*Ny; l++) {
        size_t ix = l % Nx;
        size_t iy = l / Nx;
        const double x = xmin + ix * conf_electron.dx;
        const double y = ymin + iy * conf_electron.dy;

        arma::Col<double> E0_vec = E0(x, y, 0.0);
        arma::Col<double> B0_vec = B0(x, y, 0.0);

        Ex[l] = E0_vec(0);
        Ey[l] = E0_vec(1);
        Ez[l] = E0_vec(2);
        Bx[l] = B0_vec(0);
        By[l] = B0_vec(1);
        Bz[l] = B0_vec(2);
    }

    // Interpolate E(0) and B(0).
    std::cout << "Interpolate Ex(0)." << std::endl;
    interpolate<double, order>(coeffs_Ex.data(), Ex.data(), conf_electron);
    std::cout << "Interpolate Ey(0)." << std::endl;
    interpolate<double, order>(coeffs_Ey.data(), Ey.data(), conf_electron);
    std::cout << "Interpolate Ez(0)." << std::endl;
    interpolate<double, order>(coeffs_Ez.data(), Ez.data(), conf_electron);
    std::cout << "Interpolate Bx(0)." << std::endl;
    interpolate<double, order>(coeffs_Bx.data(), Bx.data(), conf_electron);
    std::cout << "Interpolate By(0)." << std::endl;
    interpolate<double, order>(coeffs_By.data(), By.data(), conf_electron);
    std::cout << "Interpolate Bz(0)." << std::endl;
    interpolate<double, order>(coeffs_Bz.data(), Bz.data(), conf_electron);

    synchronise_fields(0,stride_t,{&coeffs_Ex,&coeffs_Ey,&coeffs_Ez,&coeffs_Bx,&coeffs_By,&coeffs_Bz});
    field_bounds integrated_E,integrated_B;
    auto Ebound=coefficient_bounds(0,stride_t,coeffs_Ex,coeffs_Ey,coeffs_Ez);
    auto Bbound=coefficient_bounds(0,stride_t,coeffs_Bx,coeffs_By,coeffs_Bz,true);
    prepare_halos(integrated_E,integrated_B,Ebound,Bbound,std::min(nt_restart,Nt)*dt);

    // Compute j_hat(0).
    std::cout << "Compute j_hat(0)." << std::endl;
    redux_2x3v::eval_j_time_integral_Hf_exact_2x3v_fourier_mpi<order>(
                0, jx_hat_re_electron, jx_hat_im_electron, jy_hat_re_electron, 
                jy_hat_im_electron, jz_hat_re_electron, jz_hat_im_electron,
                coeffs_Ex, coeffs_Ey, coeffs_Ez, coeffs_Bx, coeffs_By, coeffs_Bz, 
                conf_electron, &interpolant_electron->boxes.indices);

    redux_2x3v::eval_j_time_integral_Hf_exact_2x3v_fourier_mpi<order>(
                0, jx_hat_re_ion, jx_hat_im_ion, jy_hat_re_ion, 
                jy_hat_im_ion, jz_hat_re_ion, jz_hat_im_ion,
                coeffs_Ex, coeffs_Ey, coeffs_Ez, coeffs_Bx, coeffs_By, coeffs_Bz, 
                conf_ion, &interpolant_ion->boxes.indices);

    #pragma omp parallel for
    for(size_t l = 0; l < Nx*Ny; l++){
        jx_hat_re[l] = jx_hat_re_electron[l] + jx_hat_re_ion[l];
        jx_hat_im[l] = jx_hat_im_electron[l] + jx_hat_im_ion[l];

        jy_hat_re[l] = jy_hat_re_electron[l] + jy_hat_re_ion[l];
        jy_hat_im[l] = jy_hat_im_electron[l] + jy_hat_im_ion[l];

        jz_hat_re[l] = jz_hat_re_electron[l] + jz_hat_re_ion[l];
        jz_hat_im[l] = jz_hat_im_electron[l] + jz_hat_im_ion[l];
    }

    std::cout << "First output." << std::endl;
    auto stat_file=root_file("stats.txt");
    auto kin_energy_entropy_file=root_file("kinetic_energy_and_entropy.txt");
    auto placeholder_file=root_file("placeholder.txt");
    double kinetic_energy = 0.0;
    double entropy = 0.0;
    {
        // Plotting:
        kinetic_energy_and_entropy_2x3v<double,order>(0, placeholder_file, coeffs_Ex, coeffs_Ey, coeffs_Ez, coeffs_Bx, coeffs_By, coeffs_Bz, conf_electron, conf_ion, kinetic_energy, entropy, true, 0, plotting_N,plotting_N,1,1,1,1,1,1,true,"_xy");
        kinetic_energy_and_entropy_2x3v<double,order>(0, placeholder_file, coeffs_Ex, coeffs_Ey, coeffs_Ez, coeffs_Bx, coeffs_By, coeffs_Bz, conf_electron, conf_ion, kinetic_energy, entropy, true, 0, plotting_N,1,plotting_N,1,1,plotting_N,1,1,true,"_xu");
        kinetic_energy_and_entropy_2x3v<double,order>(0, placeholder_file, coeffs_Ex, coeffs_Ey, coeffs_Ez, coeffs_Bx, coeffs_By, coeffs_Bz, conf_electron, conf_ion, kinetic_energy, entropy, true, 0, 1,1,plotting_N,plotting_N,1,plotting_N,plotting_N,1,true,"_uv");
    }
    kinetic_energy_and_entropy_2x3v<double,order>(0,kin_energy_entropy_file,coeffs_Ex,coeffs_Ey,coeffs_Ez,coeffs_Bx,coeffs_By,coeffs_Bz,conf_electron,conf_ion,kinetic_energy,entropy,false,0,Nx,Ny,Nu_e,Nv_e,Nw_e,Nu_i,Nv_i,Nw_i,false); 
    if (root()) do_stats_2x3v<double, order>(0,kinetic_energy,entropy,stat_file,coeffs_Ex,coeffs_Ey,coeffs_Ez,coeffs_Bx,coeffs_By,coeffs_Bz,conf_electron,false,0,plotting_N,plotting_N,true);

    auto gle_file=root_file("gle.txt");
    double rho_integration_error = 0.0;
    gle_file << 0 << " " << 0 << " " << rho_integration_error << std::endl;

    // Test
    redux_2x3v::eval_rho_ham_lie_Hf_HB_HE_2x3v_velocity_mpi<order>(
                            0, rho_electron, coeffs_Ex, coeffs_Ey, coeffs_Ez, 
                            coeffs_Bx, coeffs_By, coeffs_Bz, conf_electron, interpolant_electron->boxes.indices);

    redux_2x3v::eval_rho_ham_lie_Hf_HB_HE_2x3v_velocity_mpi<order>(
                            0, rho_ion, coeffs_Ex, coeffs_Ey, coeffs_Ez, 
                            coeffs_Bx, coeffs_By, coeffs_Bz, conf_ion, interpolant_ion->boxes.indices);
    double rho_mean = 0.0;
    #pragma omp parallel for reduction(+:rho_mean)
    for (size_t i = 0; i < rho.size(); i++) {
        rho[i] = rho_electron[i] + rho_ion[i]; 
        rho_mean += rho[i];
    }
    rho_mean /= Nx*Ny;
    
    #pragma omp parallel for
    for (size_t i = 0; i < rho.size(); i++) {
        rho[i] -= rho_mean;
    }
    auto rho_str=root_file("rho_" + std::to_string(0*dt) + ".txt");
    double rho_sum = 0;
    double rho_e_sum = 0;
    double rho_i_sum = 0;
    for(size_t l = 0; l < Nx*Ny; l++){
        rho_sum += rho[l];
        rho_e_sum += rho_electron[l];
        rho_i_sum += rho_ion[l];
        rho_str << rho[l] << " " << rho_electron[l] << " " << rho_ion[l] << std::endl;
    }
    rho_sum *= conf_electron.dx*conf_electron.dy;
    rho_e_sum *= conf_electron.dx*conf_electron.dy;
    rho_i_sum *= conf_electron.dx*conf_electron.dy;

    std::cout << "rho sum = " << rho_sum << " " << rho_e_sum << " " << rho_i_sum << std::endl;

    std::cout << "Restart time-loop." << std::endl;
    std::cout << " ---------------------------------- " << std::endl;
    double total_time = 0.0;
    size_t nt_r_curr = 1;
    auto coeff_str=root_file("coeff_str.txt");
    if (root()) write_coeffs_to_disk<order>(0,coeff_str,coeffs_Ex,coeffs_Ey,coeffs_Ez,coeffs_Bx,coeffs_By,coeffs_Bz);


    for (size_t n = 1; n <= Nt; n++) {
        nufi::stopwatch<double> timer;

        // Read fields/current integrals at time level nt_r_curr-1 on the physical grid.
        #pragma omp parallel for
        for (size_t l = 0; l < Nx*Ny; l++) {
            size_t ix = l % Nx;
            size_t iy = l / Nx;
            const double x = xmin + ix * conf_electron.dx;
            const double y = ymin + iy * conf_electron.dy;

            Ex[l] = eval<double, order>(x, y, coeffs_Ex.data() + (nt_r_curr - 1) * stride_t, conf_electron);
            Ey[l] = eval<double, order>(x, y, coeffs_Ey.data() + (nt_r_curr - 1) * stride_t, conf_electron);
            Ez[l] = eval<double, order>(x, y, coeffs_Ez.data() + (nt_r_curr - 1) * stride_t, conf_electron);
            Bx[l] = eval<double, order>(x, y, coeffs_Bx.data() + (nt_r_curr - 1) * stride_t, conf_electron);
            By[l] = eval<double, order>(x, y, coeffs_By.data() + (nt_r_curr - 1) * stride_t, conf_electron);
            Bz[l] = eval<double, order>(x, y, coeffs_Bz.data() + (nt_r_curr - 1) * stride_t, conf_electron);
        }

        // FFT Ex
        for (size_t l = 0; l < Nx*Ny; l++) {
            fft_in[l][0] = Ex[l];
            fft_in[l][1] = 0.0;
        }
        fftw_execute(plan_fwd);
        for (size_t l = 0; l < Nx*Ny; l++) {
            Ex_hat_re[l] = fft_out[l][0];
            Ex_hat_im[l] = fft_out[l][1];
        }

        // FFT Ey
        for (size_t l = 0; l < Nx*Ny; l++) {
            fft_in[l][0] = Ey[l];
            fft_in[l][1] = 0.0;
        }
        fftw_execute(plan_fwd);
        for (size_t l = 0; l < Nx*Ny; l++) {
            Ey_hat_re[l] = fft_out[l][0];
            Ey_hat_im[l] = fft_out[l][1];
        }

        // FFT Ez
        for (size_t l = 0; l < Nx*Ny; l++) {
            fft_in[l][0] = Ez[l];
            fft_in[l][1] = 0.0;
        }
        fftw_execute(plan_fwd);
        for (size_t l = 0; l < Nx*Ny; l++) {
            Ez_hat_re[l] = fft_out[l][0];
            Ez_hat_im[l] = fft_out[l][1];
        }

        // FFT Bx
        for (size_t l = 0; l < Nx*Ny; l++) {
            fft_in[l][0] = Bx[l];
            fft_in[l][1] = 0.0;
        }
        fftw_execute(plan_fwd);
        for (size_t l = 0; l < Nx*Ny; l++) {
            Bx_hat_re[l] = fft_out[l][0];
            Bx_hat_im[l] = fft_out[l][1];
        }

        // FFT By
        for (size_t l = 0; l < Nx*Ny; l++) {
            fft_in[l][0] = By[l];
            fft_in[l][1] = 0.0;
        }
        fftw_execute(plan_fwd);
        for (size_t l = 0; l < Nx*Ny; l++) {
            By_hat_re[l] = fft_out[l][0];
            By_hat_im[l] = fft_out[l][1];
        }

        // FFT Bz
        for (size_t l = 0; l < Nx*Ny; l++) {
            fft_in[l][0] = Bz[l];
            fft_in[l][1] = 0.0;
        }
        fftw_execute(plan_fwd);
        for (size_t l = 0; l < Nx*Ny; l++) {
            Bz_hat_re[l] = fft_out[l][0];
            Bz_hat_im[l] = fft_out[l][1];
        }


        // Fourier field update analogous to the Matlab code:
        // 1) H_f: Ex_hat -= Jx_int_hat, Ey_hat -= Jy_int_hat
        // 2) H_B: Ey_hat -= dt * (i k) * Bz_hat
        // 3) H_E: Bz_hat -= dt * (i k) * Ey_hat   (using updated Ey_hat from H_B)

        // 1) H_f.
        for (size_t m = 0; m < Nx*Ny; m++) {
            Ex_hat_re[m] -= jx_hat_re[m];
            Ex_hat_im[m] -= jx_hat_im[m];

            Ey_hat_re[m] -= jy_hat_re[m];
            Ey_hat_im[m] -= jy_hat_im[m];

            Ez_hat_re[m] -= jz_hat_re[m];
            Ez_hat_im[m] -= jz_hat_im[m];
        }

        // Gauge fix: Enforce zero mean of Ex in Fourier space.
        Ex_hat_re[0] = 0.0;
        Ex_hat_im[0] = 0.0;
        Ey_hat_re[0] = 0.0;
        Ey_hat_im[0] = 0.0;
        Ez_hat_re[0] = 0.0;
        Ez_hat_im[0] = 0.0;

        // 2) H_B.


        // 2) H_B.
        for (size_t my = 0; my < Ny; my++) {
            int ky_mode = fourier_mode_1d(my, Ny);
            double ky = two_pi_over_Ly * ky_mode;

            for (size_t mx = 0; mx < Nx; mx++) {
                int kx_mode = fourier_mode_1d(mx, Nx);
                double kx = two_pi_over_Lx * kx_mode;
                size_t m = my * Nx + mx;

                double bx_re = Bx_hat_re[m], bx_im = Bx_hat_im[m];
                double by_re = By_hat_re[m], by_im = By_hat_im[m];
                double bz_re = Bz_hat_re[m], bz_im = Bz_hat_im[m];

                Ex_hat_re[m] += dt * (-ky * bz_im);
                Ex_hat_im[m] += dt * ( ky * bz_re);

                Ey_hat_re[m] += dt * ( kx * bz_im);
                Ey_hat_im[m] += dt * (-kx * bz_re);

                double tmp_re = kx * by_re - ky * bx_re;
                double tmp_im = kx * by_im - ky * bx_im;

                Ez_hat_re[m] += dt * (-tmp_im);
                Ez_hat_im[m] += dt * ( tmp_re);
            }
        }

        // 3) H_E.
        for (size_t my = 0; my < Ny; my++) {
            int ky_mode = fourier_mode_1d(my, Ny);
            double ky = two_pi_over_Ly * ky_mode;

            for (size_t mx = 0; mx < Nx; mx++) {
                int kx_mode = fourier_mode_1d(mx, Nx);
                double kx = two_pi_over_Lx * kx_mode;
                size_t m = my * Nx + mx;

                double ex_re = Ex_hat_re[m], ex_im = Ex_hat_im[m];
                double ey_re = Ey_hat_re[m], ey_im = Ey_hat_im[m];
                double ez_re = Ez_hat_re[m], ez_im = Ez_hat_im[m];

                Bx_hat_re[m] += dt * ( ky * ez_im);
                Bx_hat_im[m] += dt * (-ky * ez_re);

                By_hat_re[m] += dt * (-kx * ez_im);
                By_hat_im[m] += dt * ( kx * ez_re);

                double tmp_re = kx * ey_re - ky * ex_re;
                double tmp_im = kx * ey_im - ky * ex_im;

                Bz_hat_re[m] += dt * ( tmp_im);
                Bz_hat_im[m] += dt * (-tmp_re);
            }
        }
        // IFFT Ex
        for (size_t l = 0; l < Nx*Ny; l++) {
            fft_out[l][0] = Ex_hat_re[l];
            fft_out[l][1] = Ex_hat_im[l];
        }
        fftw_execute(plan_bwd);
        for (size_t l = 0; l < Nx*Ny; l++) {
            Ex[l] = fft_in[l][0] * invNxNy;
        }

        // IFFT Ey
        for (size_t l = 0; l < Nx*Ny; l++) {
            fft_out[l][0] = Ey_hat_re[l];
            fft_out[l][1] = Ey_hat_im[l];
        }
        fftw_execute(plan_bwd);
        for (size_t l = 0; l < Nx*Ny; l++) {
            Ey[l] = fft_in[l][0] * invNxNy;
        }

        // IFFT Ez
        for (size_t l = 0; l < Nx*Ny; l++) {
            fft_out[l][0] = Ez_hat_re[l];
            fft_out[l][1] = Ez_hat_im[l];
        }
        fftw_execute(plan_bwd);
        for (size_t l = 0; l < Nx*Ny; l++) {
            Ez[l] = fft_in[l][0] * invNxNy;
        }

        // IFFT Bx
        for (size_t l = 0; l < Nx*Ny; l++) {
            fft_out[l][0] = Bx_hat_re[l];
            fft_out[l][1] = Bx_hat_im[l];
        }
        fftw_execute(plan_bwd);
        for (size_t l = 0; l < Nx*Ny; l++) {
            Bx[l] = fft_in[l][0] * invNxNy;
        }

        // IFFT By
        for (size_t l = 0; l < Nx*Ny; l++) {
            fft_out[l][0] = By_hat_re[l];
            fft_out[l][1] = By_hat_im[l];
        }
        fftw_execute(plan_bwd);
        for (size_t l = 0; l < Nx*Ny; l++) {
            By[l] = fft_in[l][0] * invNxNy;
        }

        // IFFT Bz
        for (size_t l = 0; l < Nx*Ny; l++) {
            fft_out[l][0] = Bz_hat_re[l];
            fft_out[l][1] = Bz_hat_im[l];
        }
        fftw_execute(plan_bwd);
        for (size_t l = 0; l < Nx*Ny; l++) {
            Bz[l] = fft_in[l][0] * invNxNy;
        }

        double time_compute_EB = timer.elapsed();
        std::cout << "Compute EB took " << time_compute_EB << " s." << std::endl;
        timer.reset();

        // Interpolate E(n) and B(n).
        interpolate<double, order>(coeffs_Ex.data() + nt_r_curr * stride_t, Ex.data(), conf_electron);
        interpolate<double, order>(coeffs_Ey.data() + nt_r_curr * stride_t, Ey.data(), conf_electron);
        interpolate<double, order>(coeffs_Ez.data() + nt_r_curr * stride_t, Ez.data(), conf_electron);
        interpolate<double, order>(coeffs_Bx.data() + nt_r_curr * stride_t, Bx.data(), conf_electron);
        interpolate<double, order>(coeffs_By.data() + nt_r_curr * stride_t, By.data(), conf_electron);
        interpolate<double, order>(coeffs_Bz.data() + nt_r_curr * stride_t, Bz.data(), conf_electron);

        double time_interpolate_EB = timer.elapsed();
        std::cout << "EB interpolation took " << time_interpolate_EB << " s." << std::endl;
        timer.reset();


        synchronise_fields(nt_r_curr,stride_t,{&coeffs_Ex,&coeffs_Ey,&coeffs_Ez,&coeffs_Bx,&coeffs_By,&coeffs_Bz});
        // The backward map uses E(k), then B(k-1). Bbound still refers to B(k-1).
        Ebound=coefficient_bounds(nt_r_curr,stride_t,coeffs_Ex,coeffs_Ey,coeffs_Ez);
        integrated_E.add(dt,Ebound);
        integrated_B.add(dt,Bbound);
        Bbound=coefficient_bounds(nt_r_curr,stride_t,coeffs_Bx,coeffs_By,coeffs_Bz,true);
        prepare_halos(integrated_E,integrated_B,Ebound,Bbound,std::min(nt_restart-nt_r_curr,Nt-n)*dt);

        redux_2x3v::eval_j_time_integral_Hf_exact_2x3v_fourier_mpi<order>(
                                nt_r_curr,
                                jx_hat_re_electron,jx_hat_im_electron,
                                jy_hat_re_electron,jy_hat_im_electron,
                                jz_hat_re_electron,jz_hat_im_electron,
                                coeffs_Ex,coeffs_Ey,coeffs_Ez,
                                coeffs_Bx,coeffs_By,coeffs_Bz, 
                                conf_electron, &interpolant_electron->boxes.indices);

        redux_2x3v::eval_j_time_integral_Hf_exact_2x3v_fourier_mpi<order>(
                        nt_r_curr,
                        jx_hat_re_ion,jx_hat_im_ion,
                        jy_hat_re_ion,jy_hat_im_ion,
                        jz_hat_re_ion,jz_hat_im_ion,
                        coeffs_Ex,coeffs_Ey,coeffs_Ez,
                        coeffs_Bx,coeffs_By,coeffs_Bz, 
                        conf_ion, &interpolant_ion->boxes.indices);

        #pragma omp parallel for
        for(size_t l = 0; l < Nx*Ny; l++){
            jx_hat_re[l] = jx_hat_re_electron[l] + jx_hat_re_ion[l];
            jx_hat_im[l] = jx_hat_im_electron[l] + jx_hat_im_ion[l];

            jy_hat_re[l] = jy_hat_re_electron[l] + jy_hat_re_ion[l];
            jy_hat_im[l] = jy_hat_im_electron[l] + jy_hat_im_ion[l];

            jz_hat_re[l] = jz_hat_re_electron[l] + jz_hat_re_ion[l];
            jz_hat_im[l] = jz_hat_im_electron[l] + jz_hat_im_ion[l];
        }

        double time_eval_j_hat = timer.elapsed();
        std::cout << "Eval j_hat took " << time_eval_j_hat << " s." << std::endl;
        timer.reset();

        double time_for_step = time_compute_EB + time_interpolate_EB + time_eval_j_hat;
        total_time += time_for_step;
        std::cout << "Time step " << n << " took a total of " << time_for_step << " s." << std::endl;

        if (root()) write_coeffs_to_disk<order>(nt_r_curr,coeff_str,coeffs_Ex,coeffs_Ey,coeffs_Ez,coeffs_Bx,coeffs_By,coeffs_Bz);
        
        // Statistics.
        bool comp_kin_energy = true;
        //bool comp_kin_energy = (n % (2*steps_per_1) == 0);
        bool plot_f = false; //(n % (2*steps_per_1) == 0);
        if(comp_kin_energy){
            if(plot_f){
                kinetic_energy_and_entropy_2x3v<double,order>(nt_r_curr, placeholder_file, coeffs_Ex, coeffs_Ey, coeffs_Ez, coeffs_Bx, coeffs_By, coeffs_Bz, conf_electron, conf_ion, kinetic_energy, entropy, true, n, plotting_N,plotting_N,1,1,1,1,1,1,true,"_xy");
                kinetic_energy_and_entropy_2x3v<double,order>(nt_r_curr, placeholder_file, coeffs_Ex, coeffs_Ey, coeffs_Ez, coeffs_Bx, coeffs_By, coeffs_Bz, conf_electron, conf_ion, kinetic_energy, entropy, true, n, plotting_N,1,plotting_N,1,1,plotting_N,1,1,true,"_xu");
                kinetic_energy_and_entropy_2x3v<double,order>(nt_r_curr, placeholder_file, coeffs_Ex, coeffs_Ey, coeffs_Ez, coeffs_Bx, coeffs_By, coeffs_Bz, conf_electron, conf_ion, kinetic_energy, entropy, true, n, 1,1,plotting_N,plotting_N,1,plotting_N,plotting_N,1,true,"_uv");
            }
            // Check resolution:
            kinetic_energy_and_entropy_2x3v<double,order>(nt_r_curr, kin_energy_entropy_file, coeffs_Ex, coeffs_Ey, coeffs_Ez, coeffs_Bx, coeffs_By, coeffs_Bz, conf_electron, conf_ion, kinetic_energy, entropy,true,n,Nx,Ny,Nu_e,Nv_e,Nw_e,Nu_i,Nv_i,Nw_i,false); 
        }
        bool plot_EB = (n % (10*steps_per_1) == 0);
        if (root()) do_stats_2x3v<double,order>(nt_r_curr,kinetic_energy,entropy,stat_file,coeffs_Ex, coeffs_Ey, coeffs_Ez, coeffs_Bx, coeffs_By, coeffs_Bz,conf_electron,true,n,plotting_N,plotting_N,plot_EB);
        
        if (plot_EB) {
            // The serial driver was outputting the initial rho again here.
            redux_2x3v::eval_rho_ham_lie_Hf_HB_HE_2x3v_velocity_mpi<order>(nt_r_curr,rho_electron,
                coeffs_Ex,coeffs_Ey,coeffs_Ez,coeffs_Bx,coeffs_By,coeffs_Bz,conf_electron,interpolant_electron->boxes.indices);
            redux_2x3v::eval_rho_ham_lie_Hf_HB_HE_2x3v_velocity_mpi<order>(nt_r_curr,rho_ion,
                coeffs_Ex,coeffs_Ey,coeffs_Ez,coeffs_Bx,coeffs_By,coeffs_Bz,conf_ion,interpolant_ion->boxes.indices);
            rho_mean=0;
            for (size_t l=0; l<rho.size(); ++l) {rho[l]=rho_electron[l]+rho_ion[l]; rho_mean+=rho[l];}
            rho_mean/=rho.size();
            for (auto& value:rho) value-=rho_mean;
        }
        if(plot_EB && root()){
            std::ofstream rho_str("rho_" + std::to_string(n*dt) + ".txt");
            double rho_sum = 0;
            double rho_e_sum = 0;
            double rho_i_sum = 0;
            for(size_t l = 0; l < Nx*Ny; l++){
                rho_sum += rho[l];
                rho_e_sum += rho_electron[l];
                rho_i_sum += rho_ion[l];
                rho_str << rho[l] << " " << rho_electron[l] << " " << rho_ion[l] << std::endl;
            }
            rho_sum *= conf_electron.dx*conf_electron.dy;

            std::cout << "rho mean = " << rho_mean << std::endl;
            std::cout << "rho_e mean = " << rho_e_sum/Nx/Ny << std::endl;
            std::cout << "rho_i mean = " << rho_i_sum/Nx/Ny << std::endl;

            rho_e_sum *= conf_electron.dx*conf_electron.dy;
            rho_i_sum *= conf_electron.dx*conf_electron.dy;

            std::cout << "rho sum = " << rho_sum << " " << rho_e_sum << " " << rho_i_sum << std::endl;
        }

        std::cout << "Do stats took: " << double(timer.elapsed()) << " s." << std::endl;
        std::cout << " ---------------------------------- " << std::endl;
        
        if (nt_r_curr == nt_restart) {
            timer.reset();
            std::cout << "Transporting phase-space markers through saved NuFI fields." << std::endl;
            transport_restart_particles<order>(*interpolant_electron,nt_r_curr,
                coeffs_Ex,coeffs_Ey,coeffs_Ez,coeffs_Bx,coeffs_By,coeffs_Bz,conf_electron);
            transport_restart_particles<order>(*interpolant_ion,nt_r_curr,
                coeffs_Ex,coeffs_Ey,coeffs_Ez,coeffs_Bx,coeffs_By,coeffs_Bz,conf_ion);
            integrated_E={}; integrated_B={};
            prepare_halos(integrated_E,integrated_B,Ebound,Bbound,std::min(nt_restart,Nt-n)*dt);
            const double timer_fill_restart_matrix=timer.elapsed();
            timer.reset();
            std::cout << "Particle transport/index rebuild took " << timer_fill_restart_matrix << " s.\n";
            const double mass_e=interpolant_electron->mass(), mass_i=interpolant_ion->mass();
            std::cout << "Fixed particle masses (e,i): " << mass_e
                      << " " << mass_i << '\n';

            #pragma omp parallel for
            for (size_t l = 0; l < stride_t; l++) {
                coeffs_Ex[l] = coeffs_Ex[nt_r_curr * stride_t + l];
                coeffs_Ey[l] = coeffs_Ey[nt_r_curr * stride_t + l];
                coeffs_Ez[l] = coeffs_Ez[nt_r_curr * stride_t + l];
                
                coeffs_Bx[l] = coeffs_Bx[nt_r_curr * stride_t + l];
                coeffs_By[l] = coeffs_By[nt_r_curr * stride_t + l];
                coeffs_Bz[l] = coeffs_Bz[nt_r_curr * stride_t + l];
            }

            nt_r_curr = 1;
            double timer_copy_coeff = timer.elapsed();
            double timer_restart = timer_fill_restart_matrix + timer_copy_coeff;
            std::cout << "Restart took: " << timer_restart << std::endl;
            total_time += timer_restart;
        } else {
            nt_r_curr++;
        }
    }

    fftw_destroy_plan(plan_fwd);
    fftw_destroy_plan(plan_bwd);
    fftw_free(fft_in);
    fftw_free(fft_out);

    std::cout << "Total simulation time " << total_time << " s." << std::endl;
}

// Post-process the saved six-component field history (Ex Ey Ez Bx By Bz).
using field_block_t = std::array<std::vector<double>,6>;

void read_field_block(std::ifstream& in, field_block_t& c, size_t stride)
{
    for (size_t i=0; i<stride; ++i)
        for (size_t k=0; k<6; ++k) in >> c[k][i];
}

std::vector<size_t> output_steps(const std::vector<double>& times, double timestep)
{
    std::vector<size_t> steps;
    for (double t:times) steps.push_back(std::llround(t/timestep));
    std::sort(steps.begin(),steps.end());
    steps.erase(std::unique(steps.begin(),steps.end()),steps.end());
    return steps;
}

void write_matrix(const std::string& name, const arma::mat& values)
{
    std::ofstream out(name);
    out << std::setprecision(17) << values;
}

template<size_t order>
void current_rho_from_saved_coefficients(const std::string& filename,
    const std::vector<double>& times, size_t nx, size_t ny, double timestep,
    size_t nx_plot, size_t ny_plot)
{
    const auto steps=output_steps(times,timestep);
    if (steps.empty()) return;
    const size_t stride=(nx+order-1)*(ny+order-1);
    config_t<double> conf(nx,ny,Nu_e,Nv_e,1,timestep,xmin,xmax,ymin,ymax,
                          umin_e,umax_e,vmin_e,vmax_e,&f0);
    std::ifstream in(filename);
    field_block_t prev,curr;
    for (size_t k=0; k<6; ++k) {
        prev[k].resize(stride);
        curr[k].resize(stride);
    }
    const double dx=(xmax-xmin)/nx_plot, dy=(ymax-ymin)/ny_plot;
    size_t next=0;

    for (size_t n=0; n<=steps.back(); ++n) {
        read_field_block(in,curr,stride);
        if (n==steps[next]) {
            arma::mat rho(nx_plot,ny_plot), jx, jy, jz;
            if (n>0) {
                jx.set_size(nx_plot,ny_plot);
                jy.set_size(nx_plot,ny_plot);
                jz.set_size(nx_plot,ny_plot);
            }
            #pragma omp parallel for collapse(2)
            for (size_t iy=0; iy<ny_plot; ++iy)
            for (size_t ix=0; ix<nx_plot; ++ix) {
                const double x=xmin+(ix+.5)*dx, y=ymin+(iy+.5)*dy;
                auto value=[&](size_t k) { return eval<double,order>(x,y,curr[k].data(),conf); };
                rho(ix,iy)=eval<double,order,1,0>(x,y,curr[0].data(),conf)
                          +eval<double,order,0,1>(x,y,curr[1].data(),conf);
                if (n==0) continue;
                const double dEx=(value(0)-eval<double,order>(x,y,prev[0].data(),conf))/timestep;
                const double dEy=(value(1)-eval<double,order>(x,y,prev[1].data(),conf))/timestep;
                const double dEz=(value(2)-eval<double,order>(x,y,prev[2].data(),conf))/timestep;
                jx(ix,iy)= eval<double,order,0,1>(x,y,prev[5].data(),conf)-dEx;
                jy(ix,iy)=-eval<double,order,1,0>(x,y,prev[5].data(),conf)-dEy;
                jz(ix,iy)= eval<double,order,1,0>(x,y,prev[4].data(),conf)
                          -eval<double,order,0,1>(x,y,prev[3].data(),conf)-dEz;
            }
            const std::string t=std::to_string(n*timestep)+".txt";
            write_matrix("rho_from_E_"+t,rho);
            if (n>0) {
                write_matrix("Jx_"+t,jx);
                write_matrix("Jy_"+t,jy);
                write_matrix("Jz_"+t,jz);
            }
            if (++next==steps.size()) break;
        }
        std::swap(prev,curr);
    }
}

// Backward characteristics may leave the periodic spatial box.
double periodic_f0_electron(double x, double y, double u, double v, double w)
{
    y=restart::particle_hat_2x3v::wrap(y,ymin,Ly);
    return initial_conditions::f0_electron(x,y,u,v,w);
}

double periodic_f0_ion(double x, double y, double u, double v, double w)
{
    y=restart::particle_hat_2x3v::wrap(y,ymin,Ly);
    return initial_conditions::f0_ion(x,y,u,v,w);
}


template<size_t order>
void f_from_saved_coefficients(const std::string& filename,
    const std::vector<double>& times, size_t nx, size_t ny, double timestep,
    size_t nx_p, size_t ny_p, size_t nu_p, size_t nv_p, size_t nw_p,
    double xmin_plot=xmin, double xmax_plot=xmax,
    double ymin_plot=ymin, double ymax_plot=ymax,
    double umin_plot=NAN, double umax_plot=NAN,
    double vmin_plot=NAN, double vmax_plot=NAN,
    double wmin_plot=NAN, double wmax_plot=NAN)
{
    const auto steps=output_steps(times,timestep);
    if (steps.empty()) return;
    const size_t stride=(nx+order-1)*(ny+order-1);
    config_t<double> ce(nx,ny,Nu_e,Nv_e,1,timestep,xmin,xmax,ymin,ymax,
                        umin_e,umax_e,vmin_e,vmax_e,&f0);
    config_t<double> ci(nx,ny,Nu_i,Nv_i,1,timestep,xmin,xmax,ymin,ymax,
                        umin_i,umax_i,vmin_i,vmax_i,&f0_i);
    ce.q=-1; ce.m=initial_conditions::m_e; ce.f0_2x3v=periodic_f0_electron;
    ce.Nw=Nw_e; ce.w_min=wmin_e; ce.w_max=wmax_e; ce.dw=(wmax_e-wmin_e)/Nw_e;
    ci.q= 1; ci.m=initial_conditions::m_i; ci.f0_2x3v=periodic_f0_ion;
    ci.Nw=Nw_i; ci.w_min=wmin_i; ci.w_max=wmax_i; ci.dw=(wmax_i-wmin_i)/Nw_i;
    std::ifstream in(filename);
    field_block_t c;
    for (auto& v:c) v.reserve((steps.back()+1)*stride);
    const double dx=(xmax_plot-xmin_plot)/nx_p, dy=(ymax_plot-ymin_plot)/ny_p;
    // Missing bounds use the respective species' velocity domain.
    auto bound=[](double requested, double fallback) { return std::isnan(requested)?fallback:requested; };
    const double ue=bound(umin_plot,umin_e), ve=bound(vmin_plot,vmin_e), we=bound(wmin_plot,wmin_e);
    const double ui=bound(umin_plot,umin_i), vi=bound(vmin_plot,vmin_i), wi=bound(wmin_plot,wmin_i);
    const double due=(bound(umax_plot,umax_e)-ue)/nu_p, dve=(bound(vmax_plot,vmax_e)-ve)/nv_p;
    const double dwe=(bound(wmax_plot,wmax_e)-we)/nw_p;
    const double dui=(bound(umax_plot,umax_i)-ui)/nu_p, dvi=(bound(vmax_plot,vmax_i)-vi)/nv_p;
    const double dwi=(bound(wmax_plot,wmax_i)-wi)/nw_p;
    size_t next=0;

    for (size_t n=0; n<=steps.back(); ++n) {
        for (size_t i=0; i<stride; ++i)
            for (size_t k=0; k<6; ++k) {
                double val=0;
                in >> val;
                c[k].push_back(val);
            }
        if (n!=steps[next]) continue;

        arma::mat fe(nx_p*ny_p,nu_p*nv_p*nw_p), fi(nx_p*ny_p,nu_p*nv_p*nw_p);
        #pragma omp parallel for collapse(2)
        for (size_t iy=0; iy<ny_p; ++iy)
        for (size_t ix=0; ix<nx_p; ++ix) {
            const double x=xmin_plot+(ix+.5)*dx, y=ymin_plot+(iy+.5)*dy;
            const size_t row=ix+nx_p*iy;
            for (size_t iw=0; iw<nw_p; ++iw)
            for (size_t iv=0; iv<nv_p; ++iv)
            for (size_t iu=0; iu<nu_p; ++iu) {
                const size_t col=iu+nu_p*(iv+nv_p*iw);
                fe(row,col)=redux_2x3v::eval_f_nufi_ham_lie_Hf_HB_HE_2x3v<double,order>(n,x,y,ue+(iu+.5)*due,ve+(iv+.5)*dve,we+(iw+.5)*dwe,
                    c[0],c[1],c[2],c[3],c[4],c[5],ce);
                fi(row,col)=redux_2x3v::eval_f_nufi_ham_lie_Hf_HB_HE_2x3v<double,order>(n,x,y,ui+(iu+.5)*dui,vi+(iv+.5)*dvi,wi+(iw+.5)*dwi,
                    c[0],c[1],c[2],c[3],c[4],c[5],ci);
            }
        }
        const std::string t=std::to_string(n*timestep)+".txt";
        write_matrix("f_electron_"+t,fe);
        write_matrix("f_ion_"+t,fi);
        if (++next==steps.size()) break;
    }
}

 } // namespace dim2

} // namespace nufi

int main(int argc, char** argv)
{
    int provided;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    if (provided<MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD,1);
    MPI_Comm_rank(MPI_COMM_WORLD,&nufi::dim2::mpi_rank);
    const bool postprocess=argc>1 && (std::string(argv[1])=="--current" || std::string(argv[1])=="--f");
    if (postprocess && !nufi::dim2::root()) {MPI_Finalize(); return 0;}
    if (!nufi::dim2::root()) std::cout.setstate(std::ios::badbit);
    try {
    if (argc>1 && std::string(argv[1])=="--current") {
        std::vector<double> times;
        for (int i=8; i<argc; ++i) times.push_back(std::stod(argv[i]));
        nufi::dim2::current_rho_from_saved_coefficients<4>(argv[2],times,
            std::stoul(argv[3]),std::stoul(argv[4]),std::stod(argv[5]),
            std::stoul(argv[6]),std::stoul(argv[7]));
    } else if (argc>1 && std::string(argv[1])=="--f") {
        using namespace nufi::dim2;
        double xmin_plot=xmin, xmax_plot=xmax, ymin_plot=ymin, ymax_plot=ymax;
        double umin_plot=NAN, umax_plot=NAN, vmin_plot=NAN, vmax_plot=NAN;
        double wmin_plot=NAN, wmax_plot=NAN;
        std::vector<double> times;
        for (int i=11; i<argc; ++i) {
            const std::string arg=argv[i];
            if (arg=="--x") { xmin_plot=std::stod(argv[++i]); xmax_plot=std::stod(argv[++i]); }
            else if (arg=="--y") { ymin_plot=std::stod(argv[++i]); ymax_plot=std::stod(argv[++i]); }
            else if (arg=="--u") { umin_plot=std::stod(argv[++i]); umax_plot=std::stod(argv[++i]); }
            else if (arg=="--v") { vmin_plot=std::stod(argv[++i]); vmax_plot=std::stod(argv[++i]); }
            else if (arg=="--w") { wmin_plot=std::stod(argv[++i]); wmax_plot=std::stod(argv[++i]); }
            else times.push_back(std::stod(arg));
        }
        f_from_saved_coefficients<4>(argv[2],times,
            std::stoul(argv[3]),std::stoul(argv[4]),std::stod(argv[5]),
            std::stoul(argv[6]),std::stoul(argv[7]),std::stoul(argv[8]),
            std::stoul(argv[9]),std::stoul(argv[10]),
            xmin_plot,xmax_plot,ymin_plot,ymax_plot,
            umin_plot,umax_plot,vmin_plot,vmax_plot,wmin_plot,wmax_plot);
    } else if (argc==2 && std::string(argv[1])=="--help") {
        nufi::dim2::print_simulation_help();
    } else {
        nufi::dim2::parse_simulation_parameters(argc,argv);
        nufi::dim2::print_simulation_parameters();
        nufi::dim2::periodically_restarted_nufi_maxwell_lie_exact_fourier_integral_aligned<4>(64);
    }
    } catch (const std::exception& e) {
        std::cerr << "Rank " << nufi::dim2::mpi_rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD,1);
    }
    MPI_Finalize();
    return 0;
}
