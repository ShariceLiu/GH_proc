"""Matern-5/2 models with inferred GHP lambda/omega and STP nu.

Positive parameters have independent N(center, 2**2) log priors.
Two-kernel mixtures sample effective log amplitudes, with unit Jacobian.
"""
import numpy as np
from scipy import linalg, special, optimize
from multi_model_bo import MODELS, LABELS, infer
from gh_bo_core import mixing_quadrature


def matern52(x, xp, amplitude, w):
    distance = (np.asarray(x)[:, None, :] - np.asarray(xp)[None, :, :])**2
    return kernel_terms(distance, amplitude, w)[0]


def kernel_terms(distance, amplitude, w):
    """Kernel and derivatives with respect to log(w_j), including r=0.

    w_j = ell_j^-2. k = amplitude*(1+s+s^2/3)*exp(-s), s=sqrt(5*r^2).
    The derivative has no division by r, so coincident inputs are safe.
    """
    weighted = distance*np.asarray(w)
    s = np.sqrt(5*weighted.sum(axis=-1))
    decay = amplitude*np.exp(-s)
    covariance = decay*(1+s+s*s/3)
    gradient = (-5/6*decay*(1+s))[..., None]*weighted
    return covariance, gradient



def log_bessel_k(order, argument):
    """Log K and derivatives w.r.t. order and log(argument).

    Argument derivative uses the Bessel recurrence. SciPy has no order
    derivative: use a symmetric five-point difference of log-scaled K.
    """
    scaled=special.kve(order,argument)
    logk=np.log(scaled)-argument
    h=1e-4*max(1.,abs(order))
    values=[np.log(special.kve(order+j*h,argument)) for j in (-2,-1,1,2)]
    dorder=(values[0]-8*values[1]+8*values[2]-values[3])/(12*h)
    dlogargument=-.5*argument*(special.kve(order-1,argument)+special.kve(order+1,argument))/scaled
    return logk,dorder,dlogargument


class Model:
    def __init__(self, x, y, name):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        if (name not in MODELS or self.x.ndim != 2 or self.y.shape != (len(self.x),)
                or not self.x.size or not np.isfinite(self.x).all() or not np.isfinite(self.y).all()):
            raise ValueError('Expected finite x[n,d], y[n] and a supported model')
        self.name = name
        self.d = self.x.shape[1]
        self.constant = name == 'ghp_const_beta'
        self.zero = name in ('gp_zero', 'stp_zero', 'ghp_zero')
        self.gp = name in ('gp_zero', 'gp_mu_gp')
        self.two = not (self.constant or self.zero)
        self.power = 2 if name == 'ghp_beta_gp' else 0
        self.student = name in ('stp_zero', 'stp_mu_gp')
        if self.two:
            self.center = np.log([.5, .5, 1e-4] + [25.]*self.d + [6.25]*self.d)
            self.names = (['log_v0', 'log_latent_v0', 'log_k']
                          + [f'log_w_{i+1}' for i in range(self.d)]
                          + [f'log_latent_w_{i+1}' for i in range(self.d)])
            self.swaps = [(0, 1)] + [(3+i, 3+self.d+i) for i in range(self.d)]
        else:
            self.center = np.log([.5, 1e-4] + [25.]*self.d)
            self.names = ['log_v0', 'log_k'] + [f'log_w_{i+1}' for i in range(self.d)]
            self.swaps = None
        physical = self.center.copy()
        if self.constant:
            physical = np.r_[physical, 0., 0.]
            self.names += ['mu', 'beta']
        if self.student:
            physical = np.r_[physical, np.log(3.)]
            self.names += ['log_nu_minus_2']
        elif not self.gp:
            physical = np.r_[physical, 1., 0.]
            self.names += ['lambda', 'log_omega']
        if not self.gp:
            physical = np.r_[physical, np.log(.6) if self.student else np.arcsinh(1.)]
            self.names += ['log_W']
        self.base = self.effective(physical)
        self.distances = (self.x[:, None, :] - self.x[None, :, :])**2
        self.eye = np.eye(len(self.x))

    def effective(self, physical):
        z = np.array(physical, dtype=float, copy=True)
        if self.two and not self.gp:
            t = z[..., -1].copy()
            z[..., 0] += t
            z[..., 1] += self.power*t
            z[..., 2] += t
        return z

    def physical(self, z):
        q = np.array(z, dtype=float, copy=True)
        if self.two and not self.gp:
            t = q[..., -1].copy()
            q[..., 0] -= t
            q[..., 1] -= self.power*t
            q[..., 2] -= t
        return q

    def exchange(self, q):
        trial = q.copy()
        for a, b in self.swaps or []:
            trial[[a, b]] = trial[[b, a]]
        return trial

    def target(self, z):
        z = np.asarray(z)
        if z.shape != self.base.shape or not np.isfinite(z).all():
            return -np.inf, np.zeros_like(self.base)
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                q = self.physical(z)
                W = 1. if self.gp else np.exp(q[-1])
                gradient = np.zeros_like(z)
                if self.two:
                    a, b, noise = np.exp(z[:3])
                    w = np.exp(z[3:3+self.d]); bw = np.exp(z[3+self.d:3+2*self.d])
                    first, first_grad = kernel_terms(self.distances,a,w)
                    second, second_grad = kernel_terms(self.distances,b,bw)
                    C = first+second+noise*self.eye
                    residual = self.y
                else:
                    v, k = np.exp(q[:2]); w = np.exp(q[2:2+self.d])
                    first, first_grad = kernel_terms(self.distances,W*v,w)
                    noise = W*k
                    C = first+noise*self.eye
                    mu, beta = q[2+self.d:4+self.d] if self.constant else (0., 0.)
                    residual = self.y-mu-W*beta
                L = linalg.cholesky(C, lower=True)
                alpha = linalg.cho_solve((L, True), residual)
                score = .5*(np.outer(alpha, alpha)-linalg.cho_solve((L, True), self.eye))
                lp = -len(self.y)/2*np.log(2*np.pi)-np.log(L.diagonal()).sum()-.5*residual@alpha
                gradient[0] = np.sum(score*first)
                if self.two:
                    gradient[1] = np.sum(score*second)
                    gradient[2] = noise*np.trace(score)
                    gradient[3:3+self.d] = np.sum(score[..., None]*first_grad, axis=(0, 1))
                    gradient[3+self.d:3+2*self.d] = np.sum(score[..., None]*second_grad, axis=(0, 1))
                else:
                    gradient[1] = noise*np.trace(score)
                    gradient[2:2+self.d] = np.sum(score[..., None]*first_grad, axis=(0, 1))
                    if self.constant:
                        gradient[2+self.d] = alpha.sum()-mu/4
                        gradient[3+self.d] = W*alpha.sum()-beta
                        lp += -.5*(mu/2)**2-np.log(2*np.sqrt(2*np.pi))-.5*beta**2-.5*np.log(2*np.pi)
                    if not self.gp:
                        gradient[-1] = np.sum(score*C)+W*beta*alpha.sum()
                n = len(self.center)
                standardized = (q[:n]-self.center)/2
                prior_grad = -standardized/2
                gradient[:n] += prior_grad
                lp += -.5*standardized@standardized-n*np.log(2*np.sqrt(2*np.pi))
                if not self.gp:
                    if self.student:
                        eta=q[-2]; rate=np.exp(eta)/2; shape=1+rate
                        lp += shape*np.log(rate)-special.gammaln(shape)-shape*q[-1]-rate/W
                        mix_grad = -shape+rate/W
                        # Prior is defined on eta=log(nu-2), so no extra Jacobian.
                        lp += -.5*(eta-np.log(3.))**2-.5*np.log(2*np.pi)
                        gradient[-2] = rate*(np.log(rate)+shape/rate-special.digamma(shape)-q[-1]-1/W)-(eta-np.log(3.))
                    else:
                        lam,eta=q[-3:-1]; omega=np.exp(eta)
                        logk,dorder,dlogomega=log_bessel_k(lam,omega)
                        lp += lam*q[-1]-.5*omega*(W+1/W)-np.log(2)-logk
                        mix_grad = lam-.5*omega*(W-1/W)
                        lp += -.5*((lam-1)/2)**2-np.log(2*np.sqrt(2*np.pi))-.5*eta**2-.5*np.log(2*np.pi)
                        gradient[-3] = q[-1]-dorder-(lam-1)/4
                        gradient[-2] = -.5*omega*(W+1/W)-dlogomega-eta
                    gradient[-1] += mix_grad
                    if self.two:
                        gradient[-1] -= prior_grad[0]+self.power*prior_grad[1]+prior_grad[2]
                if np.isfinite(lp) and np.isfinite(gradient).all():
                    return float(lp), gradient
        except (ValueError, FloatingPointError, linalg.LinAlgError):
            pass
        return -np.inf, np.zeros_like(self.base)


def maximize(acq, grid_size=41, starts=8):
    """Deterministic 2D grid plus bounded multistart EI refinement."""
    axis = np.linspace(0., 1., grid_size)
    xx, yy = np.meshgrid(axis, axis, indexing='xy')
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    def eligible(points):
        return np.min(np.linalg.norm(points[:, None, :]-acq.x[None, :, :], axis=-1), axis=1) > 1e-6
    values = acq(grid)
    if not np.isfinite(values).all():
        raise RuntimeError('Nonfinite acquisition')
    valid = eligible(grid)
    ids = np.flatnonzero(valid)
    ids = ids[np.argsort(-values[ids], kind='stable')]
    options = [(float(values[i]), grid[i].copy()) for i in ids[:starts]]
    for i in ids[:starts]:
        fit = optimize.minimize(lambda u: -float(acq(u[None, :])[0]), grid[i],
                                method='L-BFGS-B', bounds=[(0., 1.)]*2,
                                options={'maxiter':100, 'ftol':1e-12})
        u = np.clip(fit.x, 0., 1.)
        value = float(acq(u[None, :])[0])
        if np.isfinite(value) and eligible(u[None, :])[0]:
            options.append((value, u))
    value, point = max(options, key=lambda item: item[0])
    return (point.tolist(), value), grid, values


class ModelAcquisition:
    maximize = maximize

    def __init__(self,model,draws,method,nodes=96):
        self.model=model;self.x=model.x;self.y=model.y;self.posterior=self;self.method=method;self.cache=[]
        for q in model.physical(draws):
            if model.student:
                nu=2+np.exp(q[-2])
            elif not model.gp:
                lam,omega=q[-3],np.exp(q[-2])
            if model.constant or model.zero:
                if model.zero:
                    v,k=np.exp(q[:2]);w=np.exp(q[2:2+model.d]);mu=beta=0.
                else:
                    v,k=np.exp(q[:2]);w=np.exp(q[2:2+model.d]);mu,beta=q[2+model.d:4+model.d]
                A=matern52(self.x,self.x,v,w)+k*np.eye(len(self.x));L=linalg.cholesky(A,lower=True)
                solves=linalg.cho_solve((L,True),np.column_stack([self.y-mu,np.full(len(self.x),beta)]))
                # Integrate W conditional on each theta (Rao-Blackwellization).
                if model.name=='gp_zero':ww,weights=np.ones(1),np.ones(1)
                elif model.name=='stp_zero':ww,weights=mixing_quadrature(-(nu+len(self.x))/2,nu-2+self.y@solves[:,0],0.,nodes)
                else:ww,weights=mixing_quadrature(lam-len(self.x)/2,omega+(self.y-mu)@solves[:,0],omega+beta*solves[:,1].sum(),nodes)
                self.cache.append(dict(v=v,k=k,w=w,mu=mu,beta=beta,L=L,solves=solves,ww=ww,weights=weights))
                continue
            v,b,k=np.exp(q[:3]);w=np.exp(q[3:3+model.d]);bw=np.exp(q[3+model.d:3+2*model.d]);W=1. if model.gp else np.exp(q[-1])
            factor=W**2 if model.name=='ghp_beta_gp' else 1.
            C=W*(matern52(self.x,self.x,v,w)+k*np.eye(len(self.x)))+factor*matern52(self.x,self.x,b,bw)
            L=linalg.cholesky(C,lower=True);alpha=linalg.cho_solve((L,True),self.y)
            cache=dict(v=v,b=b,k=k,w=w,bw=bw,W=W,factor=factor,L=L,alpha=alpha)
            if method=='map':
                native_factor=W if model.name=='ghp_beta_gp' else 1.
                estimated=native_factor*matern52(self.x,self.x,b,bw)@alpha
                beta=estimated if model.name=='ghp_beta_gp' else np.zeros(len(self.x))
                mu=np.zeros(len(self.x)) if model.name=='ghp_beta_gp' else estimated
                residual=self.y-mu
                Lr=linalg.cholesky(matern52(self.x,self.x,v,w)+k*np.eye(len(self.x)),lower=True)
                solves=linalg.cho_solve((Lr,True),np.column_stack([residual,beta]))
                if model.gp:ww,weights=np.ones(1),np.ones(1)
                elif model.name=='stp_mu_gp':ww,weights=mixing_quadrature(-(nu+len(self.x))/2,nu-2+residual@solves[:,0],0.,nodes)
                else:ww,weights=mixing_quadrature(lam-len(self.x)/2,omega+residual@solves[:,0],omega+beta@solves[:,1],nodes)
                cache.update(Lr=Lr,solves=solves,ww=ww,weights=weights,native_factor=native_factor)
            self.cache.append(cache)

    def components(self,xp,index=0):
        xp=np.atleast_2d(xp);c=self.cache[index];m=self.model
        cross=matern52(xp,self.x,c['v'],c['w'])
        if m.constant or m.zero or self.method=='map':
            if m.constant or m.zero:
                location=np.full(len(xp),c['mu']);beta=np.full(len(xp),c['beta']);L=c['L']
            else:
                estimated=c['native_factor']*matern52(xp,self.x,c['b'],c['bw'])@c['alpha']
                location=np.zeros(len(xp)) if m.name=='ghp_beta_gp' else estimated
                beta=estimated if m.name=='ghp_beta_gp' else np.zeros(len(xp));L=c['Lr']
            base=location+cross@c['solves'][:,0];skew=beta-cross@c['solves'][:,1]
            solved=linalg.solve_triangular(L,cross.T,lower=True)
            var=np.maximum(c['v']-(solved**2).sum(axis=0),1e-14)
            return base[None,:]+c['ww'][:,None]*skew[None,:],c['ww'][:,None]*var[None,:],c['weights']
        cross=c['W']*cross+c['factor']*matern52(xp,self.x,c['b'],c['bw'])
        mean=cross@c['alpha'];solved=linalg.solve_triangular(c['L'],cross.T,lower=True)
        var=np.maximum(c['W']*c['v']+c['factor']*c['b']-(solved**2).sum(axis=0),1e-14)
        return mean[None,:],var[None,:],np.ones(1)

    def __call__(self,xp):
        total=np.zeros(len(np.atleast_2d(xp)))
        for i in range(len(self.cache)):
            mean,var,weights=self.components(xp,i);sd=np.sqrt(var);delta=self.y.min()-mean;z=delta/sd
            total+=weights@np.maximum(delta*special.ndtr(z)+sd*np.exp(-z*z/2)/np.sqrt(2*np.pi),0.)
        return total/len(self.cache)
