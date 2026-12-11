function [p, st] = adam_step(p, g, st, lr, t, opt)
% ADAM_STEP  Adam update for a struct of parameters (same fields/shapes).
if nargin < 6, opt = struct(); end
if ~isfield(opt,'beta1'), opt.beta1 = 0.9; end
if ~isfield(opt,'beta2'), opt.beta2 = 0.999; end
if ~isfield(opt,'eps'), opt.eps = 1e-8; end
if isempty(st), st = struct('m',[],'v',[]); end
fn = fieldnames(p);
for k = 1:numel(fn)
    f = fn{k};
    if isempty(g.(f)), continue; end
    if ~isfield(st,'m') || ~isfield(st.m, f) || isempty(st.m.(f))
        st.m.(f) = zeros(size(p.(f)),'like',p.(f));
        st.v.(f) = zeros(size(p.(f)),'like',p.(f));
    end
    st.m.(f) = opt.beta1*st.m.(f) + (1-opt.beta1)*g.(f);
    st.v.(f) = opt.beta2*st.v.(f) + (1-opt.beta2)*(g.(f).^2);
    mh = st.m.(f) / (1-opt.beta1^t);
    vh = st.v.(f) / (1-opt.beta2^t);
    p.(f) = p.(f) - lr * mh ./ (sqrt(vh) + opt.eps);
end
end
