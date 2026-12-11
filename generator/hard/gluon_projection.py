"""Integrate the unobserved hard quark at fixed measured gluon kinematics."""

import math

import numpy as np
import mpmath as mp
from scipy.interpolate import RectBivariateSpline

from generator.hard.k1_inclusive import adjoint, fundamental, panels, rule
from generator.hard.confirmed import BornPoint
from generator.inputs.dipole import width_parameters
from generator.sampling import born, window


def gluon_phase(draw, config):
    """Sample the observed gluon across the inclusive and lower H strips."""
    sampling = config["sampling"]
    old = sampling.get("hard_pt_GeV")
    extended = sampling.get("h_pt_GeV", old)
    n = draw["N"]
    index = draw["index"]
    low_n = (n + 7) // 8 if extended != old else 0
    if not low_n or index % 8:
        point = draw["point"]
        return BornPoint(point["x"], point["p"]), mp.mpf(draw["proposal_density"]) * (n - low_n), False
    lo, hi = extended[0], old[0]
    # Previously prepared runs must resume with their original low-strip draws.
    sequence = draw.get("sg_seed_sequence", [6431001, draw["pdg"] + 5, index])
    rng = np.random.default_rng(np.random.SeedSequence(sequence))
    p = lo * math.exp(math.log(hi / lo) * rng.random())
    yl, yh = born.limits(np.asarray([p]))
    shape = born.shape()
    mean, width, frac = (shape[k] for k in ("rapidity_mean", "rapidity_width", "rapidity_uniform_fraction"))
    y = float(window.normal_mixture(rng, 1, yl, yh, mean, width, frac)[0][0])
    phi = math.tau * rng.random()
    density = window.mixture_density(mp.mpf(y), mp.mpf(float(yl[0])), mp.mpf(float(yh[0])), mean, width, frac)
    density /= math.tau * p * p * math.log(hi / lo)
    x = p * math.exp(y) / config["collision"]["sqrt_s_GeV"]
    return BornPoint(x, (p * math.cos(phi), p * math.sin(phi))), low_n * density, True


def elastic_average(p, q, z, beta, cutoff):
    """Analytic azimuthal mean of the elastic, interference and local FSR terms."""
    omz = 1-z
    a = p*p + q*q + beta
    delta = np.sqrt(((p-q)**2+beta)*((p+q)**2+beta))
    qp = p*p + beta
    split = z*omz
    L = omz*p*p + z*q*q + split*beta
    C2 = (1 - (2*omz*p*p + z*a)/qp)/L
    C1 = (z/qp + split*C2)/L
    C_rel = split*C1
    signed = omz*p - z*q
    lo = abs(signed)
    hi = omz*p + z*q
    r = np.clip((cutoff**2-lo**2)/(hi**2-lo**2),0.,1.)
    sine, cosine = np.sqrt(r), np.sqrt(1-r)
    above = 2*np.arctan2(lo*cosine, hi*sine)/np.maximum(1e-300, lo*hi)
    colden = (p/z)**2 + beta
    atpole = L/split
    # Analytically cancel the apparent 1/|ell_0| in the locally subtracted integral.
    below = (2*np.sign(signed)*np.arctan2(hi*sine, lo*cosine)/(omz*atpole**2)
             * ((colden+atpole)/(z*colden)**2 - 1/qp))
    above = np.where(lo == 0, 2*cosine/np.maximum(1e-300, hi**2*sine), above)
    return beta/np.pi**2 * ((p*p/(qp*qp)+C2)*np.pi*a/delta**3
                            + C1*np.pi/delta + below + C_rel*above)


class HardGluonProjection:
    """Same hard coefficients and cut as the two-body sample, in the one-body measure."""

    def __init__(self, config, angular_data, pdf):
        self.cfg = config
        self.pdf = pdf
        self.pdg = pdf.pdg
        self.gbw = width_parameters(config["target"]["gbw"])
        self.energy = config["collision"]["sqrt_s_GeV"]
        sampling = config["sampling"]
        limits = (0., self.energy * math.sqrt(self.gbw["x_start"]))
        self.lo, self.hi = sampling.get("h_pt_GeV", sampling.get("hard_pt_GeV", limits))
        self.cutoff = config["hard"]["Lambda_GeV"]
        self.scale_min = config["hard"]["mu_min_GeV"]**2
        self.mu = config["hard"]["mu0_GeV"]
        self.axis = angular_data["axis"]
        self.inelastic = RectBivariateSpline(self.axis, self.axis, angular_data["mean"])
        self.lower_interpolator = RectBivariateSpline(self.axis[::2], self.axis[::2],
                                                      angular_data["mean"][::2,::2])
        self.radius = RectBivariateSpline(self.axis,self.axis,angular_data["mesh_radius"],kx=1,ky=1)

    def components(self, p, q, yq, yg, *, numeric=False):
        """Return dPhi_R hard density averaged over phi, with the live DPS logarithm."""
        xq, xg = p*np.exp(yq)/self.energy, q*np.exp(yg)/self.energy
        xh = (p*np.exp(-yq)+q*np.exp(-yg))/self.energy
        xp = xq+xg
        z = xq/xp
        mu2 = np.maximum(xp*xh*self.energy**2, self.scale_min)
        beta = self.gbw["Q0_sq_GeV2"] * (self.gbw["fit_x0"]/xh)**self.gbw["lambda"]
        aq, ag = p/np.sqrt(beta), np.broadcast_to(q/np.sqrt(beta),np.shape(p))
        if np.any(aq > self.axis[-1]) or np.any(ag > self.axis[-1]):
            raise ValueError("Dimensionless H projection outside its interpolation domain")
        log_shift = 2*np.pi*fundamental(aq*aq)*adjoint(ag*ag)*np.log(self.mu/np.sqrt(beta))
        mean = self.inelastic.ev(aq,ag)
        inelastic = (mean-log_shift)/beta**2
        fd = np.fromiter((self.pdf.member.xfxQ2(self.pdg,float(x),float(t))
                          for x,t in zip(xp.flat,mu2.flat)),float,xp.size).reshape(xp.shape)
        alpha = np.fromiter((self.pdf.coupling(float(t)) for t in mu2.flat),float,mu2.size).reshape(mu2.shape)
        pref = (4./3.)/(2*np.pi**2)*z*(1+z*z)*fd*alpha
        angular = elastic_average(p,q,z,beta,self.cutoff)+inelastic
        if not numeric:
            return angular * pref
        radial = self.radius.ev(aq,ag)
        interpolation = abs(mean-self.lower_interpolator.ev(aq,ag))
        return angular*pref, (radial+interpolation)*abs(pref)/beta**2

    def integrate(self, q, xg, order, *, numeric=False):
        qmax = self.hi
        Xg = q*q/(self.energy**2*xg)
        A = self.energy*(1-xg)
        B = self.energy*(self.gbw["x_start"]-Xg)
        if not self.lo <= q <= qmax or A <= 0 or B <= 0:
            return (0.,0.) if numeric else 0.
        max_p = min(qmax, math.sqrt(A*B))
        if max_p <= self.lo:
            return (0.,0.) if numeric else 0.
        yg = math.log(self.energy*xg/q)
        p_edges = np.clip([self.lo,1.,.5*q,q,2*q,5.,10.,max_p],self.lo,max_p)
        if self.lo == 0:
            p, wps = panels(np.r_[0, np.geomspace(1e-7 * max_p, max_p, 13)], order)
            measure_p = wps * p
        else:
            ps,wps = panels(np.log(p_edges),order)
            p = np.exp(ps)
            measure_p = wps * p * p
        yl,yh = np.log(p/B),np.log(A/p)
        zc_lo = np.maximum(1e-300,(p-self.cutoff)/(p+q))
        zc_hi = np.minimum(1-1e-15,(p+self.cutoff)/(p+q))
        lc_lo = np.log(zc_lo/(1-zc_lo)*q/p)
        lc_hi = np.log(zc_hi/(1-zc_hi)*q/p)
        edges = np.column_stack([yl,yh,*[np.full(p.shape,yg+t) for t in (-3.,-1.,0.,1.,3.)],
                                 yg+lc_lo,yg+lc_hi])
        edges = np.sort(np.clip(edges,yl[:,None],yh[:,None]),axis=1)
        yn,yw = rule(order)
        widths = np.diff(edges,axis=1)
        ys = edges[:,:-1,None]+widths[:,:,None]*yn
        measures = math.tau*measure_p[:,None,None]*widths[:,:,None]*yw
        pp = np.broadcast_to(p[:,None,None],ys.shape)
        active = measures > 0
        values = self.components(pp[active],q,ys[active],yg,numeric=numeric)
        if numeric:
            return tuple(float(a @ measures[active]) for a in values)
        return float(values @ measures[active])
