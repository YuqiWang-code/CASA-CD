function m = einstein_midpoint(Y, w, c)
% Einstein 中点（Beltrami-Klein 坐标下的加权平均再提升回流形）
%   Y: (n+1) x K 流形上的点; w: K x 1 非负权重（可不归一）
%   m: (n+1) x 1 中点
% 公式: u_i = y_{i,s}/y_{i,0},  gamma_i = 1/sqrt(1-||u_i||^2),
%       mbar = sum(w_i gamma_i u_i)/sum(w_i gamma_i),
%       m_0 = 1/(sqrt(c)*sqrt(1-||mbar||^2)),  m_s = m_0 * mbar
U = Y(2:end,:) ./ Y(1,:);                 % n x K
g = 1 ./ sqrt(1 - sum(U.^2, 1));          % 1 x K
mu = (U * (w(:) .* g(:))) ./ sum(w(:) .* g(:));
nu = norm(mu);
if nu >= 1
    mu = mu ./ nu .* 0.9999; nu = 0.9999; % 数值保护
end
m0 = 1 ./ (sqrt(c) .* sqrt(1 - nu^2));
m  = [m0; m0 .* mu];
end
