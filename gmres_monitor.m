function [x, res_hist, flag] = gmres_monitor(A, b, x0, tol, maxit)
% GMRES_MONITOR  Version 3: GMRES with residual norm monitoring.
%
%   This version makes explicit central
%   computational advantage of the Givens rotation:
%   residual norm ||r_n|| = |gamma_{n+1}| is available at every step
%   without forming approximate solution x_n.
%
%   Structure:
%     - Main loop only performs Arnoldi steps and Givens updates,
%       and track cheap scalar quantity |gamma_{n+1}|.
%     - Approximate solution x_n = x_0 + V_n y_n is built ONLY
%       ONCE, after the loop exits with |gamma_{n+1}| <= tol * ||r_0||.
%     - Avoids O(m*n) work when forming x at each of n iterations
%
%   Loop separates:
%       (a)  residual monitoring  (inner loop, cheap)
%       (b)  solution construction (one-time, after convergence)
%
%   Inputs / Outputs: same as gmres_basic.

m = length(b);

r0   = b - A * x0;
beta = norm(r0);

if beta == 0
    x = x0;  res_hist = 0;  flag = 0;  return;
end

% Allocate storage 
V  = zeros(m, maxit + 1);     % Krylov basis vectors
R  = zeros(maxit + 1, maxit); % upper-triangular Hessenberg factor
g  = zeros(maxit + 1, 1);     % progressively rotated RHS
g(1) = beta;

cs = zeros(maxit, 1);         % Givens cosines
sn = zeros(maxit, 1);         % Givens sines

V(:,1) = r0 / beta;

res_hist = zeros(maxit, 1);
flag     = 1;
n        = 0;

% Main loop: residual monitoring only — no x_n here.
%
%   Each iteration:
%     1. One Arnoldi step  -> new basis vector + Hessenberg column
%     2. Apply old Givens rotations to new column
%     3. Compute and apply new Givens rotation -> zero sub-diagonal
%     4. Update g -> gamma_{n+1} = -s_n * gamma_n
%     5. Check: is |gamma_{n+1}| / beta <= tol?  If yes -> EXIT LOOP.
%
%   Cost per iteration: O(m*n) for Arnoldi + O(n) for Givens updates.
%   Forming x is deferred until after the loop (cost O(m*n) once).
for n = 1 : maxit

    % Arnoldi step (modified Gram-Schmidt) 
    v = A * V(:, n);
    h = zeros(n+1, 1);

    for j = 1 : n
        h(j) = V(:,j)' * v;
        v    = v - h(j) * V(:,j);
    end
    h(n+1) = norm(v);

    breakdown = (h(n+1) < eps * beta);
    if ~breakdown
        V(:, n+1) = v / h(n+1);
    end

    % Apply previous Givens rotations Omega_1,...,Omega_{n-1} 
    for j = 1 : n-1
        tmp    =  cs(j)*h(j) + sn(j)*h(j+1);
        h(j+1) = -sn(j)*h(j) + cs(j)*h(j+1);
        h(j)   =  tmp;
    end

    % New Givens rotation Omega_n 
    rho   = sqrt(h(n)^2 + h(n+1)^2);
    cs(n) =  h(n)   / rho;
    sn(n) =  h(n+1) / rho;

    h(n)   = rho;
    h(n+1) = 0;

    R(1:n, n) = h(1:n);

    % Update RHS vector 
    %   gamma_{n+1} = -s_n * gamma_n   =>   ||r_n|| = |gamma_{n+1}|
    g(n+1) = -sn(n) * g(n);
    g(n)   =  cs(n) * g(n);

    % Residual norm check (no x_n) 
    res_hist(n) = abs(g(n+1)) / beta;

    if res_hist(n) <= tol || breakdown
        % Tolerance met: exit the monitoring loop.
        % Construct x_n once below.
        flag = 0;
        break;
    end

end   % end residual-monitoring loop

% Solution construction (once)
%
%   Terminate loop, form approximate solution:
%     1.  Back-solve  R_n y_n = g_n(1:n)   (upper triangular)
%     2.  x_n = x_0 + V_n y_n           
%
%   x_n is explicitly computed.
y = R(1:n, 1:n) \ g(1:n);        % back substitution
x = x0 + V(:, 1:n) * y;          % form approximate solution

res_hist = res_hist(1:n);

end