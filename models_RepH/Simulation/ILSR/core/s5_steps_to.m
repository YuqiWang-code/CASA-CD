function s = s5_steps_to(hist, thr)
% S5_STEPS_TO  First sampled step whose training loss is <= thr (Inf otherwise).
s = Inf;
k = find(hist.val <= thr, 1, 'first');
if ~isempty(k); s = hist.step(k); end
end
