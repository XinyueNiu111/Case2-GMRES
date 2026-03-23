function [x, res_hist, flag] = gmres_givens(A, b, x0, tol, maxit)
% GMRES_GIVENS  Version 2: GMRES with progressive Givens rotations.
%
%   Maintain QR factorisation of H~_n progressively: at each
%   Arnoldi step n, apply previous rotations Omega_1,...,Omega_{n-1}
%   to the new column of H~, and then compute a new rotation Omega_n
%   to zero the sub-diagonal entry h_{n+1,n}.
%
%   After n steps, factorisation is  Q_G^T H~_n = R_n  where R_n is
%   upper triangular, and transformed RHS is  g_n = Q_G^T (beta e_1).
%   Residual norm is available without forming x_n:
%
%       ||r_n||_2 = |gamma_{n+1}|        
%
%   where gamma_{n+1} is the (n+1)-th component of g after all rotations.
%   Recover at convergence the solution by back-substitution:
%
%       y_n = R_n \ g_n(1:n),    x_n = x_0 + V_n y_n   
%
%   Inputs / Outputs: same as gmres_basic.

m = length(b);

r0   = b - A * x0;
beta = norm(r0);

if beta == 0
    x = x0;  res_hist = 0;  flag = 0;  return;
end

% Allocate storage 
V  = zeros(m, maxit + 1);     % Arnoldi basis vectors v_1,...,v_{n+1}
R  = zeros(maxit + 1, maxit); % upper triangular factor of H~_n

% g is the progressively rotated RHS vector; initially g = beta * e_1
% After n rotations: g(n+1) = gamma_{n+1}, ||r_n|| = |gamma_{n+1}|
g  = zeros(maxit + 1, 1);
g(1) = beta;

% Givens rotation parameters  
cs = zeros(maxit, 1);         % cosines  c_j
sn = zeros(maxit, 1);         % sines    s_j

V(:,1)   = r0 / beta;         % v_1 = r_0 / beta

res_hist = zeros(maxit, 1);
flag     = 1;
x        = x0;
n        = 0;

for n = 1 : maxit

    % Arnoldi step (modified Gram-Schmidt)
    % Produces new Krylov vector v_{n+1} and column h of H~
    v = A * V(:, n);
    h = zeros(n+1, 1);                    % new column of H~_n

    for j = 1 : n
        h(j) = V(:,j)' * v;
        v    = v - h(j) * V(:,j);
    end
    h(n+1) = norm(v);

    breakdown = (h(n+1) < eps * beta);    % lucky breakdown check
    if ~breakdown
        V(:, n+1) = v / h(n+1);
    end

    % Apply previous Givens rotations Omega_1,...,Omega_{n-1}
    % to new column h 
    % Each rotation acts on entries (j, j+1):
    %   [ h(j)   ]  <-  [  c_j   s_j ] [ h(j)   ]
    %   [ h(j+1) ]      [ -s_j   c_j ] [ h(j+1) ]
    for j = 1 : n-1
        tmp    =  cs(j)*h(j) + sn(j)*h(j+1);
        h(j+1) = -sn(j)*h(j) + cs(j)*h(j+1);
        h(j)   =  tmp;
    end

    % Compute new Givens rotation Omega_n to eliminate h(n+1)
    %   rho  = sqrt( h(n)^2 + h(n+1)^2 )
    %   c_n  = h(n)   / rho
    %   s_n  = h(n+1) / rho
    % After rotation:  h(n) <- rho,  h(n+1) <- 0
    rho   = sqrt(h(n)^2 + h(n+1)^2);
    cs(n) =  h(n)   / rho;
    sn(n) =  h(n+1) / rho;

    h(n)   = rho;              % updated diagonal entry of R
    h(n+1) = 0;                % sub-diagonal zeroed by rotation

    % Store fully updated column in upper triangular factor R
    R(1:n, n) = h(1:n);

    % Apply Omega_n to the RHS vector g  
    %   gamma_{n+1} = -s_n * gamma_n
    %   gamma_n     =  c_n * gamma_n
    % Key: ||r_n||_2 = |gamma_{n+1}| 
    g(n+1) = -sn(n) * g(n);
    g(n)   =  cs(n) * g(n);

    % Relative residual norm estimate 
    res_hist(n) = abs(g(n+1)) / beta;

    if res_hist(n) <= tol || breakdown
        flag = 0;
        break;
    end

end

% Build the approximate solution (once)
%   Solve upper triangular system:  R_n y_n = g_n(1:n)
%   Then recover:  x_n = x_0 + V_n y_n      
y = R(1:n, 1:n) \ g(1:n);
x = x0 + V(:, 1:n) * y;

res_hist = res_hist(1:n);

end