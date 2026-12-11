%% check_gen.m — 对比历史 gen_split 与 s9_s6_fix 的 gen_pair（全部 12 个单元）
clear; clc;
addpath('F:/Code_Repositories_2/CursorCode/CASA-CD/models_RepH/Simulation/ILSR/core');
d=8; m=9; R=5; nq=4; NOISES=[0.2 0.35 0.7]; DELTAS={'strong','weak'};
for gs=8001
    st1=RandStream('mt19937ar','Seed',gs);
    st2=RandStream('mt19937ar','Seed',gs);
    stp=RandStream('mt19937ar','Seed',9100+gs);
    for nz=NOISES
        for di=1:2
            dn=DELTAS{di};
            for si=1:2
                nsc=40; if si==2; nsc=60; end
                [K1,Q1,g1,s1]=hist_gen(d,m,R,nsc,nq,nz,0.25*strcmp(dn,'weak')+0.9*strcmp(dn,'strong'),st1);
                [dsC,~]=new_gen(d,m,R,nsc,nq,nz,0.25*strcmp(dn,'weak')+0.9*strcmp(dn,'strong'),st2,stp);
                fprintf('gs%d nz%.2f %s split%d: K %.2e Q %.2e grp %d\n', ...
                    gs,nz,dn,si,max(abs(K1(:)-dsC.K(:))),max(abs(Q1(:)-dsC.Q(:))), ...
                    sum(g1~=dsC.grpK)+sum(s1~=dsC.nstateK));
            end
        end
    end
end
% 用 test_weak_0p2 重算 H-ilsr top1（与 S6 同 map/同 eval 口径）
st2=RandStream('mt19937ar','Seed',gs); stp=RandStream('mt19937ar','Seed',9100+gs);
for nz=NOISES; for di=1:2; for si=1:2
    nsc=40; if si==2; nsc=60; end
    [~,dsC]=new_gen(d,m,R,nsc,nq,nz,0.25*strcmp(DELTAS{di},'weak')+0.9*strcmp(DELTAS{di},'strong'),st2,stp);
end; end; end
stm=RandStream('mt19937ar','Seed',gs+300);
Rm=lorentz_rotation(rotation_givens(0.8*randn(stm,d*(d-1)/2,1)));
Bm=lorentz_boost(0.8*randn(stm,d,1));
F=0.4*eye(m)+0.2*Rm+0.2*Bm+0.2*(Bm*Rm);
FQ=lorentz_normalize(F*dsC.Q); FK=lorentz_normalize(F*dsC.K);
d2=lorentz_dist2(FQ,FK); [~,km]=min(d2,[],2);
top1=mean(reshape(dsC.grpK(km),[],1)==(1:numel(km))');
top1st=mean((reshape(dsC.grpK(km),[],1)==(1:numel(km))') & (reshape(dsC.nstateK(km),[],1)==dsC.nstateQ));
fprintf('H-ilsr test weak .2: top1_scene=%.4f top1_state=%.4f sumF=%.6f\n',top1,top1st,sum(abs(F(:))));

function [K,Q,g,ns]=hist_gen(d,m,R,nscene,nq,noise,delta,st)
K=zeros(m,nscene*2*R); Q=zeros(m,nscene*nq); g=zeros(1,nscene*2*R); ns=g; ck=0; cq=0;
for s=1:nscene
    h=randn(st,d,1); h=1.2*h/norm(h); u=randn(st,d,1); u=u/norm(u);
    for state=0:1; for r=1:R
        c=0.35*randn(st,d,1); a=noise*randn(st,d,1); v=h+c+state*delta*u+a;
        ck=ck+1; K(:,ck)=lift(v); g(ck)=s; ns(ck)=state;
    end; end
    for q=1:nq
        y=mod(q-1,2); c=0.35*randn(st,d,1); a=noise*randn(st,d,1); v=h+c+y*delta*u+a;
        cq=cq+1; Q(:,cq)=lift(v);
    end
end
end
function [dsC,dsP]=new_gen(d,m,R,nscene,nq,noise,delta,st,stp)
K=zeros(m,nscene*2*R); Q0=zeros(m,nscene*nq); QP=Q0; g=zeros(1,nscene*2*R); ns=g;
gq=zeros(nscene*nq,1); nq2=gq; isp=false(nscene*nq,1); ck=0; cq=0;
for s=1:nscene
    h=randn(st,d,1); h=1.2*h/norm(h); u=randn(st,d,1); u=u/norm(u);
    for state=0:1; for r=1:R
        c=0.35*randn(st,d,1); a=noise*randn(st,d,1); v=h+c+state*delta*u+a;
        ck=ck+1; K(:,ck)=lift(v); g(ck)=s; ns(ck)=state;
    end; end
    for q=1:nq
        y=mod(q-1,2); c=0.35*randn(st,d,1); a=noise*randn(st,d,1);
        isp(q)=false; if y==0; isp(q)=rand(stp)<0.5; end
        pv=zeros(d,1); if isp(q); dir=randn(stp,d,1); pv=1.6*noise*dir/norm(dir); end
        v=h+c+y*delta*u+a; cq=cq+1; Q0(:,cq)=lift(v); QP(:,cq)=lift(v+pv);
        gq(cq)=s; nq2(cq)=y;
    end
end
dsC=struct('K',K,'Q',Q0,'grpK',g,'nstateK',ns,'grpQ',gq,'nstateQ',nq2);
dsP=dsC; dsP.Q=QP; dsP.is_pseudo=isp; dsP.pseudo_norm=zeros(nscene*nq,1);
end
function x=lift(v); x=[sqrt(1+sum(v.^2,1));v]; end
