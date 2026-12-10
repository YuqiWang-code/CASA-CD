function rho = spearman_corr(a, b)
% SPEARMAN_CORR  Rank correlation, implemented without toolboxes.
ra = rank_data(a);
rb = rank_data(b);
ra = ra - mean(ra);
rb = rb - mean(rb);
den = sqrt(sum(ra.^2) * sum(rb.^2));
if den == 0
    rho = 0;
else
    rho = sum(ra .* rb) / den;
end
end
