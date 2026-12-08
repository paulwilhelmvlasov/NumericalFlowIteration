#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <mpi.h>
#include <limits>
#include <stdexcept>
#include <vector>

// Moving, fixed-mass phase-space markers. The cells form a regular 5D
// lookup grid; two contiguous uint32_t arrays implement a CSR cell index.
// No particle links, tree traversal or ordering of particle storage.
namespace nufi::restart {

struct particle_hat_2x3v {
    struct particle { double x, y, u, v, w, mass; };
    struct neighbours { std::array<size_t,3> index; int count=0; };

    double xmin, xmax, ymin, ymax;
    double umin, umax, vmin, vmax, wmin, wmax;
    double Lx, Ly;
    std::array<double,5> h;
    double inv_kernel_volume;
    size_t nx, ny, nu, nv, nw, cell_count;
    std::vector<particle> particles;
    std::vector<uint32_t> cell_offsets, particle_indices;
    std::vector<size_t> velocity_cell; // compact blocks of occupied velocity cells

    particle_hat_2x3v(double xmin_, double xmax_, double ymin_, double ymax_,
        double umin_, double umax_, double vmin_, double vmax_, double wmin_, double wmax_,
        size_t nx_, size_t ny_, size_t nu_, size_t nv_, size_t nw_)
        : xmin(xmin_), xmax(xmax_), ymin(ymin_), ymax(ymax_),
          umin(umin_), umax(umax_), vmin(vmin_), vmax(vmax_), wmin(wmin_), wmax(wmax_),
          Lx(xmax-xmin), Ly(ymax-ymin),
          h({Lx/nx_, Ly/ny_, (umax-umin)/nu_, (vmax-vmin)/nv_, (wmax-wmin)/nw_}),
          inv_kernel_volume(1.0/(h[0]*h[1]*h[2]*h[3]*h[4])),
          nx(nx_), ny(ny_), nu(nu_), nv(nv_), nw(nw_), cell_count(nx_*ny_*nu_*nv_*nw_)
    {
        if (nx<2 || ny<2 || nu<2 || nv<2 || nw<2 || !(inv_kernel_volume>0))
            throw std::invalid_argument("Invalid particle-hat cell grid.");
    }

    static double wrap(double x, double origin, double length) noexcept {
        x-=origin;
        x-=length*std::floor(x/length);
        return x+origin;
    }

    // Initial sampling is midpoint quadrature in populated spatial cells.
    // Thus the maximum initial marker count is nx*ny*nu*nv*nw per species.
    template<class Distribution, class Density, class Owns>
    void initialise_owned(Distribution&& f0, Density&& rho0,
                    double relative_density_cutoff, double reference_density, Owns owns)
    {
        particles.clear();
        const double cutoff=relative_density_cutoff*reference_density;
        // Preselect the locally owned velocity markers once, not for each spatial cell.
        std::vector<std::array<double,3>> velocities;
        for (size_t iw=0; iw<nw; ++iw)
        for (size_t iv=0; iv<nv; ++iv)
        for (size_t iu=0; iu<nu; ++iu) {
            const double u=umin+(iu+.5)*h[2], v=vmin+(iv+.5)*h[3], w=wmin+(iw+.5)*h[4];
            if (owns(u,v,w)) velocities.push_back({u,v,w});
        }
        size_t active=0;
        for (size_t iy=0; iy<ny; ++iy)
        for (size_t ix=0; ix<nx; ++ix)
            active+=rho0(xmin+(ix+.5)*h[0],ymin+(iy+.5)*h[1])>=cutoff;
        particles.reserve(active*velocities.size());
        const double dvol=1.0/inv_kernel_volume;
        for (size_t iy=0; iy<ny; ++iy) {
            const double y=ymin+(iy+.5)*h[1];
            for (size_t ix=0; ix<nx; ++ix) {
                const double x=xmin+(ix+.5)*h[0];
                if (rho0(x,y)<cutoff) continue;
                for (const auto& vel:velocities) {
                    const double mass=f0(x,y,vel[0],vel[1],vel[2])*dvol;
                    if (mass>0) particles.push_back({x,y,vel[0],vel[1],vel[2],mass});
                }
            }
        }
    }

    template<class Distribution, class Density>
    void initialise(Distribution&& f0, Density&& rho0, double cutoff, double reference) {
        initialise_owned(f0,rho0,cutoff,reference,[](double,double,double){return true;});
        rebuild();
    }

    // The same global factor is applied once, at initialisation. Marker masses
    // remain constant during every subsequent transport/restart.
    double rescale_to_mass(double target_mass) {
        const double before=mass();
        if (!(target_mass>0) || !(before>0))
            throw std::invalid_argument("Cannot rescale an empty or nonpositive-mass particle cloud.");
        const double factor=target_mass/before;
        for (auto& p:particles) p.mass*=factor;
        return factor;
    }

    double mass() const noexcept {
        double sum=0;
        for (const auto& p:particles) sum+=p.mass;
        return sum;
    }

    // Move markers only at restart, then rebuild the cell membership index.
    template<class Flow>
    void transport(Flow&& flow) {
        #pragma omp parallel for schedule(static)
        for (size_t i=0; i<particles.size(); ++i) {
            flow(particles[i]);
            particles[i].x=wrap(particles[i].x,xmin,Lx);
            particles[i].y=wrap(particles[i].y,ymin,Ly);
        }
        rebuild();
    }

    // O(number of cells + number of particles) counting / prefix sum.
    // We temporarily use cell_offsets as insertion cursors, then shift it
    // back to standard CSR offsets. No extra full-sized cursor array.
    void rebuild() {
        if (particles.size()>std::numeric_limits<uint32_t>::max())
            throw std::overflow_error("Too many particles for uint32_t cell index.");
        // A radial shell is not a Cartesian box. Allocate spatial CSR blocks only
        // for velocity cells containing owned or halo particles (including clamped edge bins).
        const size_t absent=std::numeric_limits<size_t>::max();
        velocity_cell.assign(nu*nv*nw,absent);
        for (const auto& p:particles) velocity_cell[velocity_of(p)]=0;
        size_t active=0;
        for (auto& c:velocity_cell) if (c!=absent) c=active++;
        cell_count=nx*ny*active;
        cell_offsets.assign(cell_count+1,0);
        particle_indices.resize(particles.size());
        for (const auto& p:particles) ++cell_offsets[cell_of(p)+1];
        for (size_t i=1; i<=cell_count; ++i) cell_offsets[i]+=cell_offsets[i-1];
        for (size_t i=0; i<particles.size(); ++i)
            particle_indices[cell_offsets[cell_of(particles[i])]++]=static_cast<uint32_t>(i);
        for (size_t i=cell_count; i>0; --i) cell_offsets[i]=cell_offsets[i-1];
        cell_offsets[0]=0;
    }

    double eval(double x, double y, double u, double v, double w) const noexcept {
        if (particles.empty()) return 0;
        x=wrap(x,xmin,Lx);
        y=wrap(y,ymin,Ly);
        const auto ix=adjacent(x,xmin,h[0],nx,true);
        const auto iy=adjacent(y,ymin,h[1],ny,true);
        const auto iu=adjacent(u,umin,h[2],nu,false);
        const auto iv=adjacent(v,vmin,h[3],nv,false);
        const auto iw=adjacent(w,wmin,h[4],nw,false);
        double sum=0;
        for (int kw=0; kw<iw.count; ++kw)
            for (int kv=0; kv<iv.count; ++kv)
                for (int ku=0; ku<iu.count; ++ku) {
                    const size_t vc=velocity_cell[iu.index[ku]+nu*(iv.index[kv]+nv*iw.index[kw])];
                    if (vc==std::numeric_limits<size_t>::max()) continue;
                    for (int ky=0; ky<iy.count; ++ky)
                        for (int kx=0; kx<ix.count; ++kx) {
                            const size_t c=ix.index[kx]+nx*(iy.index[ky]+ny*vc);
                            for (size_t k=cell_offsets[c]; k<cell_offsets[c+1]; ++k) {
                                const particle& p=particles[particle_indices[k]];
                                const double dx0=std::abs(x-p.x);
                                const double dx=1-std::min(dx0,Lx-dx0)/h[0]; if (dx<=0) continue;
                                const double dy0=std::abs(y-p.y);
                                const double dy=1-std::min(dy0,Ly-dy0)/h[1]; if (dy<=0) continue;
                                const double du=1-std::abs(u-p.u)/h[2]; if (du<=0) continue;
                                const double dv=1-std::abs(v-p.v)/h[3]; if (dv<=0) continue;
                                const double dw=1-std::abs(w-p.w)/h[4]; if (dw<=0) continue;
                                sum+=p.mass*dx*dy*du*dv*dw;
                            }
                        }
                }
        return sum*inv_kernel_volume;
    }

private:
    static size_t bin(double x, double origin, double width, size_t n) noexcept {
        if (x<=origin) return 0;
        if (x>=origin+n*width) return n-1;
        return std::min(static_cast<size_t>((x-origin)/width),n-1);
    }

    static neighbours adjacent(double x, double origin, double width, size_t n, bool periodic) noexcept {
        const size_t c=bin(x,origin,width,n);
        neighbours z;
        z.index[z.count++]=c;
        if (c>0) z.index[z.count++]=c-1;
        else if (periodic) z.index[z.count++]=n-1;
        const size_t right=(c+1==n?0:c+1);
        bool present=false;
        for (int i=0; i<z.count; ++i) present|=z.index[i]==right;
        if ((c+1<n || periodic) && !present) z.index[z.count++]=right;
        return z;
    }

    size_t velocity_of(const particle& p) const noexcept {
        return bin(p.u,umin,h[2],nu)+nu*(bin(p.v,vmin,h[3],nv)+nv*bin(p.w,wmin,h[4],nw));
    }

    size_t cell_of(const particle& p) const noexcept {
        return bin(p.x,xmin,h[0],nx)+nx*(bin(p.y,ymin,h[1],ny)+ny*velocity_cell[velocity_of(p)]);
    }
};

// Shells partition the original Cartesian quadrature, not a spherical quadrature.
// Cuts are chosen from its sorted radii, approximately balancing quadrature work.
struct radial_shells {
    int rank=0, size=1;
    std::vector<double> cuts;
    std::vector<size_t> indices;

    static double radius(double u,double v,double w) noexcept { return std::hypot(u,v,w); }
    int owner(double r) const noexcept {
        return int(std::upper_bound(cuts.begin(),cuts.end(),r)-cuts.begin());
    }
    bool owns(double u,double v,double w) const noexcept { return owner(radius(u,v,w))==rank; }
    double lower(int r) const noexcept { return r==0?0:cuts[r-1]; }
    double upper(int r) const noexcept { return r==size-1?std::numeric_limits<double>::infinity():cuts[r]; }

    template<class Config>
    void initialise(const Config& conf) {
        MPI_Comm_rank(MPI_COMM_WORLD,&rank);
        MPI_Comm_size(MPI_COMM_WORLD,&size);
        std::vector<double> radii;
        radii.reserve(conf.Nu*conf.Nv*conf.Nw);
        for (size_t iu=0; iu<conf.Nu; ++iu)
        for (size_t iv=0; iv<conf.Nv; ++iv)
        for (size_t iw=0; iw<conf.Nw; ++iw)
            radii.push_back(radius(conf.u_min+(iu+.5)*conf.du,conf.v_min+(iv+.5)*conf.dv,conf.w_min+(iw+.5)*conf.dw));
        auto sorted=radii;
        std::sort(sorted.begin(),sorted.end());
        cuts.clear(); indices.clear();
        for (int r=1; r<size; ++r) {
            const size_t k=sorted.size()*size_t(r)/size_t(size);
            cuts.push_back(k==0?sorted.front():sorted[k-1]+.5*(sorted[k]-sorted[k-1]));
        }
        for (size_t a=0; a<radii.size(); ++a) if (owner(radii[a])==rank) indices.push_back(a);
    }
};

struct particle_hat_2x3v_mpi : particle_hat_2x3v {
    using particle_hat_2x3v::particle_hat_2x3v;
    radial_shells shells;
    size_t n_owned=0;
    double halo=-1, covered_min2=0, covered_max2=0;

    double kernel_radius() const noexcept { return std::hypot(h[2],h[3],h[4]); }
    double owned_mass() const noexcept {
        double sum=0;
        for (size_t i=0; i<n_owned; ++i) sum+=particles[i].mass;
        return sum;
    }
    double mass() const {
        double sum=owned_mass();
        MPI_Allreduce(MPI_IN_PLACE,&sum,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        return sum;
    }
    double rescale_to_mass(double target) {
        const double before=mass();
        if (!(target>0) || !(before>0)) throw std::invalid_argument("Cannot rescale nonpositive global particle mass.");
        const double factor=target/before;
        for (auto& p:particles) p.mass*=factor;
        return factor;
    }

    template<class Distribution,class Density>
    void initialise(Distribution&& f0,Density&& rho0,double cutoff,double reference) {
        initialise_owned(f0,rho0,cutoff,reference,[&](double u,double v,double w){return shells.owns(u,v,w);});
        n_owned=particles.size();
    }

    // Exchange only unique owned particles. One copy per destination, even if a
    // halo spans several shells. Counts/displacements are in particles, not doubles.
    template<class Destinations>
    std::vector<particle> exchange(Destinations&& destinations) const {
        static_assert(sizeof(particle)==6*sizeof(double));
        const int P=shells.size;
        std::vector<size_t> counts(P,0);
        for (size_t i=0; i<n_owned; ++i)
            destinations(particles[i],[&](int r){++counts[r];});
        std::vector<int> sc(P),rc(P),sd(P),rd(P);
        size_t ns=0,nr=0;
        const size_t limit=std::numeric_limits<int>::max();
        for (int r=0; r<P; ++r) {
            if (counts[r]>limit-ns) throw std::overflow_error("MPI particle send count exceeds INT_MAX.");
            sd[r]=int(ns); sc[r]=int(counts[r]); ns+=counts[r];
        }
        MPI_Alltoall(sc.data(),1,MPI_INT,rc.data(),1,MPI_INT,MPI_COMM_WORLD);
        for (int r=0; r<P; ++r) {
            if (size_t(rc[r])>limit-nr) throw std::overflow_error("MPI particle receive count exceeds INT_MAX.");
            rd[r]=int(nr); nr+=size_t(rc[r]);
        }
        std::vector<particle> packed(ns), received(nr);
        auto cursor=sd;
        for (size_t i=0; i<n_owned; ++i)
            destinations(particles[i],[&](int r){packed[cursor[r]++]=particles[i];});
        MPI_Datatype type;
        MPI_Type_contiguous(6,MPI_DOUBLE,&type);
        MPI_Type_commit(&type);
        MPI_Alltoallv(packed.data(),sc.data(),sd.data(),type,received.data(),rc.data(),rd.data(),type,MPI_COMM_WORLD);
        MPI_Type_free(&type);
        return received;
    }

    void refresh_halo(double width) {
        particles.resize(n_owned);
        auto received=exchange([&](const particle& p,auto emit) {
            const double r=shells.radius(p.u,p.v,p.w);
            const int first=shells.owner(std::max(0.0,r-width));
            const int last=shells.owner(r+width);
            for (int j=first; j<=last; ++j)
                if (j!=shells.rank && shells.lower(j)<shells.upper(j)) emit(j);
        });
        particles.insert(particles.end(),received.begin(),received.end());
        halo=width;
        const double margin=halo-kernel_radius();
        const double lo=std::max(0.0,shells.lower(shells.rank)-margin);
        const double hi=shells.upper(shells.rank)+margin;
        const double eps=64*std::numeric_limits<double>::epsilon();
        const double lo_safe=std::max(0.0,lo-eps*std::max(1.0,lo));
        const double hi_safe=hi+eps*std::max(1.0,hi);
        covered_min2=lo_safe*lo_safe; covered_max2=hi_safe*hi_safe;
        rebuild();
    }

    void ensure_halo(double radial_displacement,double forecast=0) {
        const double required=kernel_radius()+radial_displacement;
        if (required>halo) refresh_halo(kernel_radius()+std::max(radial_displacement,forecast));
    }

    template<class Flow>
    void transport(Flow&& flow) {
        particles.resize(n_owned); // never transport halo copies
        #pragma omp parallel for schedule(static)
        for (size_t i=0; i<n_owned; ++i) {
            flow(particles[i]);
            particles[i].x=wrap(particles[i].x,xmin,Lx);
            particles[i].y=wrap(particles[i].y,ymin,Ly);
        }
        auto received=exchange([&](const particle& p,auto emit) {
            const int dest=shells.owner(shells.radius(p.u,p.v,p.w));
            if (dest!=shells.rank) emit(dest);
        });
        size_t keep=0;
        for (const auto& p:particles)
            if (shells.owner(shells.radius(p.u,p.v,p.w))==shells.rank) particles[keep++]=p;
        particles.resize(keep);
        particles.insert(particles.end(),received.begin(),received.end());
        n_owned=particles.size(); halo=-1; // driver builds the next interval's halo
    }

    double eval(double x,double y,double u,double v,double w) const noexcept {
        const double r2=u*u+v*v+w*w;
        if (halo<0 || !(r2>=covered_min2 && r2<=covered_max2) || !std::isfinite(r2)) {
            // No MPI from OpenMP threads (MPI_THREAD_FUNNELED). Never silently use an incomplete halo.
            std::fprintf(stderr,"NuFI-PIC: rank %d has an insufficient radial halo (r=%.17g, margin=%.17g).\n",shells.rank,std::sqrt(r2),halo-kernel_radius());
            std::abort();
        }
        return particle_hat_2x3v::eval(x,y,u,v,w);
    }
};

} // namespace nufi::restart
