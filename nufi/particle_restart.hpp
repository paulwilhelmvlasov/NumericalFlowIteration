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
        // Allocate spatial CSR blocks only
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

// Cartesian boxes partition the midpoint quadrature; exterior boxes own
// transported particles outside the original velocity domain as well.
struct cartesian_boxes {
    int rank=0, size=1;
    std::array<int,3> dims={1,1,1};
    std::array<std::vector<double>,3> cuts;
    std::vector<size_t> indices;

    int coordinate(int axis,double x) const noexcept {
        return int(std::upper_bound(cuts[axis].begin(),cuts[axis].end(),x)-cuts[axis].begin());
    }
    int rank_of(int i,int j,int k) const noexcept { return (i*dims[1]+j)*dims[2]+k; }
    std::array<int,3> coordinates(int r) const noexcept {
        return {r/(dims[1]*dims[2]),(r/dims[2])%dims[1],r%dims[2]};
    }
    int owner(double u,double v,double w) const noexcept {
        return rank_of(coordinate(0,u),coordinate(1,v),coordinate(2,w));
    }
    bool owns(double u,double v,double w) const noexcept { return owner(u,v,w)==rank; }
    double lower(int axis,int c) const noexcept {
        return c==0?-std::numeric_limits<double>::infinity():cuts[axis][c-1];
    }
    double upper(int axis,int c) const noexcept {
        return c==dims[axis]-1?std::numeric_limits<double>::infinity():cuts[axis][c];
    }

    template<class Config>
    void initialise(const Config& conf,std::array<int,3> requested={0,0,0}) {
        MPI_Comm_rank(MPI_COMM_WORLD,&rank);
        MPI_Comm_size(MPI_COMM_WORLD,&size);
        dims=requested;
        int fixed=1;
        for (int d:dims) if (d>0) {
            if (d>size/fixed) throw std::invalid_argument("Invalid Cartesian MPI grid.");
            fixed*=d;
        }
        if (size%fixed || (dims[0] && dims[1] && dims[2] && fixed!=size))
            throw std::invalid_argument("Cartesian MPI grid must divide the rank count.");
        if (MPI_Dims_create(size,3,dims.data())!=MPI_SUCCESS)
            throw std::runtime_error("MPI_Dims_create failed.");
        const std::array<size_t,3> N={conf.Nu,conf.Nv,conf.Nw};
        const std::array<double,3> origin={conf.u_min,conf.v_min,conf.w_min};
        const std::array<double,3> h={conf.du,conf.dv,conf.dw};
        for (int a=0;a<3;++a) {
            if (size_t(dims[a])>N[a]) throw std::invalid_argument("More MPI boxes than quadrature points along a velocity axis.");
            cuts[a].clear();
            for (int j=1;j<dims[a];++j)
                cuts[a].push_back(origin[a]+(N[a]*size_t(j)/size_t(dims[a]))*h[a]);
        }
        indices.clear();
        for (size_t iu=0;iu<N[0];++iu)
        for (size_t iv=0;iv<N[1];++iv)
        for (size_t iw=0;iw<N[2];++iw)
            if (owns(origin[0]+(iu+.5)*h[0],origin[1]+(iv+.5)*h[1],origin[2]+(iw+.5)*h[2]))
                indices.push_back(iw+N[2]*(iv+N[1]*iu));
    }
};

// Integrated bounds on the vector field norm and on its three components.
// For B, axis[a] instead bounds the norm of the component perpendicular to a.
struct field_bounds {
    double norm=0;
    std::array<double,3> axis={0,0,0};
    void add(double dt,const field_bounds& b) noexcept {
        norm+=dt*b.norm;
        for (int a=0;a<3;++a) axis[a]+=dt*b.axis[a];
    }
};

// Bound displacement of a backward characteristic starting at speed <= vmax.
// E kicks increase speed by at most |q/m| integral |E|. Rotations preserve
// speed, and |d v_a/d angle| <= speed * |B_perp,a|/|B|.
inline std::array<double,3> cartesian_displacement(double vmax,double qom,
    const field_bounds& E,const field_bounds& B,double epsilon=0) noexcept {
    const double kick=qom*E.norm, speed=vmax+kick;
    std::array<double,3> d;
    for (int a=0;a<3;++a)
        d[a]=std::min(qom*E.axis[a]+speed*qom*B.axis[a],2*vmax+kick)+epsilon;
    return d;
}

struct particle_hat_2x3v_mpi : particle_hat_2x3v {
    using particle_hat_2x3v::particle_hat_2x3v;
    cartesian_boxes boxes;
    size_t n_owned=0;
    std::array<double,3> halo={-1,-1,-1}, covered_lo={}, covered_hi={};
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
        initialise_owned(f0,rho0,cutoff,reference,[&](double u,double v,double w){return boxes.owns(u,v,w);});
        n_owned=particles.size();
    }

    // Exchange only unique owned particles. One copy per destination, even if a
    // halo spans several boxes. Counts/displacements are in particles, not doubles.
    template<class Destinations>
    std::vector<particle> exchange(Destinations&& destinations) const {
        static_assert(sizeof(particle)==6*sizeof(double));
        const int P=boxes.size;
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

    void refresh_halo(const std::array<double,3>& width) {
        particles.resize(n_owned);
        auto received=exchange([&](const particle& p,auto emit) {
            const std::array<double,3> v={p.u,p.v,p.w};
            std::array<int,3> first,last;
            for (int a=0;a<3;++a) {
                first[a]=boxes.coordinate(a,v[a]-width[a]);
                last[a]=boxes.coordinate(a,v[a]+width[a]);
            }
            for (int i=first[0];i<=last[0];++i)
            for (int j=first[1];j<=last[1];++j)
            for (int k=first[2];k<=last[2];++k) {
                const int dest=boxes.rank_of(i,j,k);
                if (dest!=boxes.rank) emit(dest);
            }
        });
        particles.insert(particles.end(),received.begin(),received.end());
        halo=width;
        const auto c=boxes.coordinates(boxes.rank);
        for (int a=0;a<3;++a) {
            const double margin=halo[a]-h[a+2];
            covered_lo[a]=boxes.lower(a,c[a])-margin;
            covered_hi[a]=boxes.upper(a,c[a])+margin;
        }
        rebuild();
    }

    void ensure_halo(const std::array<double,3>& displacement,const std::array<double,3>& forecast={0,0,0}) {
        bool grow=halo[0]<0;
        std::array<double,3> width;
        for (int a=0;a<3;++a) {
            // No exchange or coverage restriction along an unsplit axis.
            if (boxes.dims[a]>1 && h[a+2]+displacement[a]>halo[a]) grow=true;
            width[a]=std::max(halo[a],h[a+2]+std::max(displacement[a],forecast[a]));
        }
        if (grow) refresh_halo(width);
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
            const int dest=boxes.owner(p.u,p.v,p.w);
            if (dest!=boxes.rank) emit(dest);
        });
        size_t keep=0;
        for (const auto& p:particles)
            if (boxes.owner(p.u,p.v,p.w)==boxes.rank) particles[keep++]=p;
        particles.resize(keep);
        particles.insert(particles.end(),received.begin(),received.end());
        n_owned=particles.size(); halo={-1,-1,-1}; // driver builds the next interval's halo
    }

    double eval(double x,double y,double u,double v,double w) const noexcept {
        const std::array<double,3> vel={u,v,w};
        for (int a=0;a<3;++a) {
            if (halo[a]<0 || !std::isfinite(vel[a]) || vel[a]<covered_lo[a] || vel[a]>covered_hi[a]) {
                // No MPI from OpenMP threads (MPI_THREAD_FUNNELED).
                std::fprintf(stderr,"NuFI-PIC: rank %d insufficient Cartesian halo, axis=%d, v=%.17g, interval=[%.17g,%.17g].\n",
                    boxes.rank,a,vel[a],covered_lo[a],covered_hi[a]);
                std::abort();
            }
        }
        return particle_hat_2x3v::eval(x,y,u,v,w);
    }
};

} // namespace nufi::restart
