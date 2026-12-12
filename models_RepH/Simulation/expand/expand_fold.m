function mf = expand_fold(m)
% 把训练图（多分支）折叠为部署图（单路核 + 偏置），BN 冻结后折入
% 折叠后部署前向：单卷积 + 同一 sinhc 锚（s 保持原值）——数学上严格等价
if strcmp(m.kind,'spp')
    [Wdw, bdw] = fold_stage(m.br, 7, m.Cin, m.Cin, true);
    [Wpw, bpw] = fold_stage(m.pw{1}, 1, m.Cin, m.Cin, false);
    mf = struct('kind', m.kind, 'dw', Wdw, 'dw_b', bdw, 'pw', Wpw, 'b', bpw, ...
                's', m.s, 'Cin', m.Cin, 'Cout', m.Cout, 'K', 7);
    return;
end
if any(strcmp(m.kind, {'temporal','pairfuse'}))
    dcin = 2*m.Cin;
else
    dcin = m.Cin;
end
[Wf, bf] = fold_stage(m.br, m.K, dcin, m.Cout, m.K == 3 || m.K == 7);
mf = struct('kind', m.kind, 'pw', Wf, 'b', bf, 's', m.s, ...
            'Cin', dcin, 'Cout', m.Cout, 'K', m.K);
end

% ---------- 单段折叠 ----------
function [Wf, bf] = fold_stage(branches, K, cin, cout, diag_embed)
Wf = zeros(K, K, cin, cout);
bf = zeros(1, cout);
c0 = floor((K+1)/2);
for i = 1:numel(branches)
    b = branches{i};
    switch b.kind
        case 'boost'
            if isfield(b,'Wb')
                chx = cosh(b.xi(:));
                for ci = 1:cin
                    for co = 1:min(cout, size(b.Wb,1))
                        Wf(1,1,ci,co) = Wf(1,1,ci,co) + chx(co)*b.Wb(co,ci);
                    end
                end
                bf = bf + reshape(sinh(b.xi(:)), 1, min(cout,size(b.Wb,1)));
            else
                n = numel(b.sc);
                if n == 1
                    % 标量提升：全通道恒等（广播语义）
                    for ci = 1:cin
                        Wf(c0,c0,ci,ci) = Wf(c0,c0,ci,ci) + b.sc(1);
                    end
                    bf = bf + b.sh(1)*ones(1,cout);
                else
                    for ci = 1:min(n,cin)
                        Wf(c0,c0,ci,ci) = Wf(c0,c0,ci,ci) + b.sc(ci);
                    end
                    bf = bf + reshape(b.sh,1,min(n,cout));
                end
            end
        case 'fan'
            e = b.e(:); n = numel(e);
            for cj = 1:n
                for co = 1:min(n,cout)
                    Wf(1,1,cj,co) = Wf(1,1,cj,co) + b.gam*e(cj)*e(co);
                end
            end
        case 'diag'
            n = min(numel(b.d), cin);
            for ci = 1:n
                Wf(1,1,ci,ci) = Wf(1,1,ci,ci) + b.d(ci);
            end
        case 'lowrank'
            W2 = b.U * b.V;              % (cin x cout)，U(cin,r)*V(r,cout)
            t = b.g ./ sqrt(b.sg.^2 + 1e-5);
            for ci = 1:cin
                for co = 1:cout
                    Wf(1,1,ci,co) = Wf(1,1,ci,co) + t(co)*W2(co,ci); % conv2d_forward 语义: y(co)=Σ_ci W(ci,co)x(ci)
                end
            end
            bf = bf + reshape(t.*(0 - b.mu) + b.be, 1, cout);
        otherwise  % conv 分支（含差异支路）
            [Wp, bp] = fold_conv_branch(b);
            [kh, kw, ~] = size(Wp);
            if b.dil > 1
                % 膨胀卷积展开到稠密核：c0 + (u - ck)*dil
                ck_h = floor((kh+1)/2); ck_w = floor((kw+1)/2);
                for u = 1:kh
                    for v = 1:kw
                        dh = c0 + (u - ck_h)*b.dil;
                        dw_ = c0 + (v - ck_w)*b.dil;
                        if diag_embed
                            for ci = 1:min(cin,cout)
                                Wf(dh,dw_,ci,ci) = Wf(dh,dw_,ci,ci) + Wp(u,v,1,min(ci,size(Wp,4)));
                            end
                        else
                            Wf(dh,dw_,1:size(Wp,3),1:size(Wp,4)) = ...
                                Wf(dh,dw_,1:size(Wp,3),1:size(Wp,4)) + Wp(u,v,:,:);
                        end
                    end
                end
            else
                offh = floor((K - kh)/2); offw = floor((K - kw)/2);
                if diag_embed
                    for ci = 1:min(cin,cout)
                        Wf(offh+1:offh+kh, offw+1:offw+kw, ci, ci) = ...
                            Wf(offh+1:offh+kh, offw+1:offw+kw, ci, ci) + Wp(:,:,1,min(ci,size(Wp,4)));
                    end
                elseif b.diff
                    % 差异支路：cat[L;H] 或 cat[P;Q] 上 [−W; +W]
                    Cm = size(Wp,3);
                    Wcat = zeros(1,1,cin,cout);
                    Wcat(1,1,1:Cm,:) = -reshape(Wp,1,1,Cm,[]);
                    Wcat(1,1,Cm+1:2*Cm,:) = reshape(Wp,1,1,Cm,[]);
                    Wf = Wf + Wcat;
                else
                    Wf(offh+1:offh+kh, offw+1:offw+kw, 1:size(Wp,3), 1:size(Wp,4)) = ...
                        Wf(offh+1:offh+kh, offw+1:offw+kw, 1:size(Wp,3), 1:size(Wp,4)) + Wp;
                end
            end
            bf = bf + bp;
    end
end
end

% ---------- 单分支 BN 折入 ----------
function [Wp, bp] = fold_conv_branch(b)
Wp = b.W;
bp = b.b;
if b.has_bn
    t = b.g ./ sqrt(b.sg.^2 + 1e-5);
    Wp = bsxfun(@times, Wp, reshape(t,1,1,1,numel(t)));
    bp = bsxfun(@times, bp, t) - bsxfun(@times, b.mu, t) + b.be;
end
end
