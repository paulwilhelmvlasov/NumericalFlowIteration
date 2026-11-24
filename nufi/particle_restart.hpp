#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
        if (nx<2 || ny<2 || nu<2 || nv<2 || nw<2 || !(inv_kernel_volume>0) ||
            cell_count>std::numeric_limits<uint32_t>::max()-1)
            throw std::invalid_argument("Invalid particle-hat cell grid.");
    }

    static double wrap(double x, double origin, double length) noexcept {
        x-=origin;
        x-=length*std::floor(x/length);
        return x+origin;
    }

    // Initial sampling is midpoint quadrature in populated spatial cells.
    // Thus the maximum initial marker count is nx*ny*nu*nv*nw per species.
    template<class Distribution, class Density>
    void initialise(Distribution&& f0, Density&& rho0,
                    double relative_density_cutoff, double reference_density)
    {
        particles.clear();
        const double cutoff=relative_density_cutoff*reference_density;
        size_t active=0;
        for (size_t iy=0; iy<ny; ++iy)
            for (size_t ix=0; ix<nx; ++ix)
                active+=rho0(xmin+(ix+.5)*h[0],ymin+(iy+.5)*h[1])>=cutoff;
        particles.reserve(active*nu*nv*nw);
        const double dvol=1.0/inv_kernel_volume;
        for (size_t iy=0; iy<ny; ++iy) {
            const double y=ymin+(iy+.5)*h[1];
            for (size_t ix=0; ix<nx; ++ix) {
                const double x=xmin+(ix+.5)*h[0];
                if (rho0(x,y)<cutoff) continue;
                for (size_t iw=0; iw<nw; ++iw) {
                    const double w=wmin+(iw+.5)*h[4];
                    for (size_t iv=0; iv<nv; ++iv) {
                        const double v=vmin+(iv+.5)*h[3];
                        for (size_t iu=0; iu<nu; ++iu) {
                            const double u=umin+(iu+.5)*h[2];
                            const double mass=f0(x,y,u,v,w)*dvol;
                            if (mass>0) particles.push_back({x,y,u,v,w,mass});
                        }
                    }
                }
            }
        }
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
                for (int ku=0; ku<iu.count; ++ku)
                    for (int ky=0; ky<iy.count; ++ky)
                        for (int kx=0; kx<ix.count; ++kx) {
                            const size_t c=flatten(ix.index[kx],iy.index[ky],iu.index[ku],iv.index[kv],iw.index[kw]);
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

    size_t flatten(size_t ix,size_t iy,size_t iu,size_t iv,size_t iw) const noexcept {
        return ix+nx*(iy+ny*(iu+nu*(iv+nv*iw)));
    }

    size_t cell_of(const particle& p) const noexcept {
        return flatten(bin(p.x,xmin,h[0],nx),bin(p.y,ymin,h[1],ny),
                       bin(p.u,umin,h[2],nu),bin(p.v,vmin,h[3],nv),bin(p.w,wmin,h[4],nw));
    }
};

} // namespace nufi::restart
