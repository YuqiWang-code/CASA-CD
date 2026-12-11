function st = bn_running_update(st, r, beta)
% BN_RUNNING_UPDATE  EMA of the unnormalised input-space branch mean.
%   st.rbar : current estimate (empty on the first batch)
%   st.count: number of batches seen
%   st.sumx / st.suma : exact accumulators used by the final recalibration
if nargin < 3 || isempty(beta); beta = 0.1; end
r = r(:);
if ~isfield(st, 'count') || st.count == 0
    st.rbar = r;
else
    st.rbar = (1 - beta) * st.rbar + beta * r;
end
st.count = st.count + 1;
if ~isfield(st, 'sumx'); st.sumx = zeros(size(r), 'like', r); st.suma = 0; end
st.sumx = st.sumx + r;
st.suma = st.suma + 1;
end
