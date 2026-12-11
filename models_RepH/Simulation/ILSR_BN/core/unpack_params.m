function [G, acc] = unpack_params(G, P, step, Xprobe)
% UNPACK_PARAMS  Write updated parameters back, projecting onto the legal set.
acc = true;
switch G.kind
    case 'ilsr'
        K = numel(G.P.kind);
        G.alpha = P{1};
        for i = 1:K
            j = 1 + i;
            if ~isempty(P{j}); G.P.b{i} = P{j}; end
        end
        for i = 1:K
            j = 1 + K + i;
            if ~isempty(P{j}); G.P.raw{i} = P{j}; end
        end
        [G.Ls, G.parts] = ilsr_build(G.P);
    case {'plain', 'plain_c'}
        Mold = G.M;
        dM = step{1};
        if isfield(G, 'project') && G.project
            [dM, acc] = cone_feasible_step(Mold, dM);
            G.M = Mold - dM;
        else
            % Legality guard: backtrack until every probe output stays on the
            % future cone.  The model is not allowed to leave the legal set,
            % but the step is not forced through the (much stronger) cone
            % certificate.
            for k = 0:12
                trial = Mold - dM;
                if trial_ok(G, trial, Xprobe)
                    acc = true; G.M = trial; return
                end
                dM = 0.5 * dM;
            end
            acc = false; G.M = Mold;
        end
    case 'euclid'
        K = numel(G.Ws);
        G.alpha = P{1};
        for i = 1:K; G.Ws{i} = P{1 + i}; end
        for i = 1:K; G.bs{i} = P{1 + K + i}; end
    otherwise
        error('unpack:kind', 'Unknown arm kind "%s".', G.kind);
end
end

function ok = trial_ok(G, M, X)
switch G.kind
    case 'plain'
        S = M * X;
    case 'plain_c'
        [C, ~] = center_boost(G.cbar, G.eta(1));
        S = diag([1, ones(1, size(C, 1) - 1)]) * C * M * X;
end
q = ml_q_guard(S);
ok = all(q < 0) && all(S(1, :) > 0) && all(isfinite(q));
end

function q = ml_q_guard(S)
q = -(S(1, :).^2) + sum(S(2:end, :).^2, 1);
end
