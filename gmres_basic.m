function [x, res_hist, flag] = gmres_basic(A, b, x0, tol, maxit)
% GMRES_BASIC  Version 1: Basic GMRES via direct least-squares solve.
%
%   At iteration n, obtain approximate solution x_n by
%   minimising the residual norm over the Krylov subspace K_n:
%
%       x_n = x_0 + Q_n * y_n,   y_n = argmin || H~_n y - beta*e_1 ||_2
%
%   where H~_n is the (n+1)-by-n upper Hessenberg matrix produced by the
%   Arnoldi process, and beta = ||r_0||.  Solve least-squares problem
%   with MATLAB's backslash operator.
%
%   Inputs:
%     A     : m-by-m square matrix 
%     b     : right-hand side vector (m-by-1)
%     x0    : initial guess (m-by-1); use zeros(m,1) for zero start
%     tol   : relative residual tolerance  ||r_n||/||r_0|| <= tol
%     maxit : maximum number of Arnoldi steps
%
%   Outputs:
%     x        : approximate solution at termination
%     res_hist : vector of relative residual norms at each iteration
%     flag     : 0 = converged,  1 = maximum iterations reached

m = length(b);

% Initial residual r_0 = b - A*x_0
r0   = b - A * x0;
beta = norm(r0);          % beta = ||r_0||  

if beta == 0
    x = x0;  res_hist = 0;  flag = 0;  return;
end

% Allocate storage 
% Q(:,1:n+1) : orthonormal basis of K_{n+1} built by Arnoldi
% H_tilde    : (maxit+1)-by-maxit upper Hessenberg matrix
Q       = zeros(m, maxit + 1);
H_tilde = zeros(maxit + 1, maxit);

Q(:,1) = r0 / beta;       % q_1 = r_0 / ||r_0||  (first Krylov vector)

res_hist = zeros(maxit, 1);
flag     = 1;
x        = x0;            % fallback if no iterations complete
n        = 0;

for n = 1 : maxit

    % Arnoldi step (modified Gram-Schmidt)
    % Builds one new column of H~_n and next basis vector q_{n+1}.
    % A Q_n = Q_{n+1} H~_n   
    v = A * Q(:, n);                       % v = A q_n

    for j = 1 : n
        H_tilde(j, n) = Q(:,j)' * v;      % h_{j,n}  = q_j' v
        v             = v - H_tilde(j,n) * Q(:,j);   % orthogonalise
    end

    H_tilde(n+1, n) = norm(v);            % h_{n+1,n} = ||v||

    % Lucky breakdown: r_0 in K_n (exact solution is in K_n)
    if H_tilde(n+1, n) < eps * beta
        Q(:, n+1) = zeros(m, 1);          
        flag = 0;
        % still form the solution before breaking
        rhs = zeros(n+1, 1);  rhs(1) = beta;
        y   = H_tilde(1:n+1, 1:n) \ rhs;
        x   = x0 + Q(:, 1:n) * y;
        res_hist(n) = norm(b - A*x) / beta;
        break;
    end

    Q(:, n+1) = v / H_tilde(n+1, n);     % q_{n+1} = v / h_{n+1,n}

    % Solve the (n+1)-by-n least-squares problem
    %
    %   min_{y in R^n}  || H~_n y - beta*e_1 ||_2
    %
    % The residual norm satisfies  ||r_n|| = min_y || H~_n y - beta*e_1 ||
    rhs = zeros(n+1, 1);
    rhs(1) = beta;                        % RHS = beta * e_1
    y = H_tilde(1:n+1, 1:n) \ rhs;       % least-squares solve

    % Approximate solution  x_n = x_0 + Q_n y_n
    x = x0 + Q(:, 1:n) * y;

    % True residual norm for accuracy, and sanity check
    res_hist(n) = norm(b - A*x) / beta;

    if res_hist(n) <= tol
        flag = 0;
        break;
    end

end

res_hist = res_hist(1:n);

end