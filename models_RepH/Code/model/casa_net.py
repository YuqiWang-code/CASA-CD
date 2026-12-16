"""Native MobileNetV2 features, TAR, joint pyramid context and DCR."""
import torch
from torch import nn
from torch.nn import functional as F

from model.mobilenet_v2 import mobilenet_v2
from model.str_tar import MultiScaleTAR
from model.str_dcr import build_decoder
from model.layers.pyramid_context import AuxiliaryContext
from model.layers.euclidean_context import EuclideanContext
from model.layers.hyperbolic_context import HyperbolicContext, MatchedEuclideanContext
from model.layers.manifold_context import ManifoldContext
from model.layers.difference_context import DifferenceContext


class CASANet(nn.Module):
    def __init__(self, pretrained_path=None, module="none", context_seed=2333,
                 context_heads=1, detail_head=False, detail_target="area",
                 tar_variant="reparam", decoder_variant="reparam", support="cell",
                 kv_hierarchy="flat", freeze_tau=False, edge_supervision=False,
                 edge_detach="retrieval", aggregate_mode="lorentz",
                 prototype_pooling="euclidean", reparam_mode="reparam", hra_opt=False,
                 reph_arm="legacy", la_arm="none", strain_arm="none",
                 cth_arm="none", cth_scales=None, mcs_arm="none", mcs_scales=None,
                 mid_scale=None):
        super().__init__()
        if reparam_mode not in ("reparam", "lrepopt", "lrep_expand"):
            raise ValueError(f"unknown re-parameterization mode: {reparam_mode}")
        context_type = {"none": AuxiliaryContext, "hyperbolic": HyperbolicContext,
                        "manifold": ManifoldContext,
                        "qkv": EuclideanContext, "matched": MatchedEuclideanContext,
                        "difference": DifferenceContext}[module]
        if module in ("difference", "manifold") and tar_variant not in (
                "spp", "spp1", "diff", *MultiScaleTAR.CHANGE_GATE_VARIANTS):
            raise ValueError("the difference context needs a temporal difference stream "
                             "(--tar-variant spp, spp1, diff or a change-gate variant)")
        self.module = module
        self.tar_variant = tar_variant
        self.decoder_variant = decoder_variant
        self.encoder = mobilenet_v2(pretrained_path)
        from model.str_hyper_tar import MultiScaleHyperTAR
        from model.layers.lgr_geometry import REPH_ARMS
        if reph_arm not in REPH_ARMS:
            raise ValueError(f"unknown --reph-arm: {reph_arm}")
        self.reph_arm = reph_arm
        self.reph = dict(REPH_ARMS[reph_arm] or {})
        from model.layers.la_lgr import LA_ARMS, MultiScaleLA
        from model.layers.la_lgr_corrected import LA_CORRECTED_ARMS, MultiScaleLGCorrected
        if la_arm not in LA_ARMS and la_arm not in LA_CORRECTED_ARMS:
            raise ValueError(f"unknown --la-arm: {la_arm}")
        corrected = la_arm in LA_CORRECTED_ARMS and la_arm != "none"
        la_cfg = (LA_CORRECTED_ARMS if corrected else LA_ARMS)[la_arm]
        if la_cfg is not None:
            if reph_arm != "legacy" or tar_variant != "reparam" or decoder_variant != "reparam" \
                    or reparam_mode != "reparam":
                raise ValueError("LA-LGR arms require --reph-arm legacy, --tar-variant reparam, "
                                 "--decoder-variant reparam and reparam_mode reparam")
        self.la_arm = la_arm
        self.la = None
        if la_cfg is not None:
            cls = MultiScaleLGCorrected if corrected else MultiScaleLA
            self.la = cls((24, 32, 96, 320), dim=64, groups=8, **la_cfg)
        from model.layers.lorentz_strain import STRAIN_ARMS, MultiScaleStrain
        if strain_arm not in STRAIN_ARMS:
            raise ValueError(f"unknown --strain-arm: {strain_arm}")
        if strain_arm != "none" and la_arm != "none":
            raise ValueError("--strain-arm and --la-arm are mutually exclusive")
        if strain_arm != "none" and (reph_arm != "legacy" or tar_variant != "reparam"
                                     or decoder_variant != "reparam" or reparam_mode != "reparam"):
            raise ValueError("Strain arms require --reph-arm legacy, --tar-variant/--decoder-variant "
                             "reparam and reparam_mode reparam")
        self.strain_arm = strain_arm
        self.strain = None
        if STRAIN_ARMS[strain_arm] is not None:
            cfg = dict(STRAIN_ARMS[strain_arm])
            self.strain = MultiScaleStrain(groups=8, family=cfg["family"],
                                           strain=cfg["strain"], trep=cfg["trep"])
        from model.layers.cth_rep import ARMS as CTH_ARMS, MultiScaleCTH
        if cth_arm not in CTH_ARMS:
            raise ValueError(f"unknown --cth-arm: {cth_arm}")
        if cth_arm != "none":
            if (reph_arm != "legacy" or la_arm != "none" or strain_arm != "none"
                    or module != "none" or tar_variant != "reparam"
                    or decoder_variant != "reparam" or reparam_mode != "reparam"):
                raise ValueError("CTH arms require --reph-arm legacy, --module none, "
                                 "--la-arm none, --strain-arm none and the reparam TAR/decoder")
        self.cth_arm = cth_arm
        if cth_arm != "none":
            # the evidence head is zero-initialised; keep the global RNG stream
            # untouched so CTRL and every CTH arm start from identical weights
            with torch.random.fork_rng():
                self.cth = MultiScaleCTH(cth_arm, scales=cth_scales)
        else:
            self.cth = None
        from model.layers.mcs_rep import ARMS as MCS_ARMS, MultiScaleMCS
        if mcs_arm != "none" and mcs_arm not in MCS_ARMS:
            raise ValueError(f"unknown --mcs-arm: {mcs_arm}")
        if mcs_arm != "none":
            if (reph_arm != "legacy" or la_arm != "none" or strain_arm != "none"
                    or cth_arm != "none" or module != "none"
                    or tar_variant != "reparam" or decoder_variant != "reparam"
                    or reparam_mode != "reparam"):
                raise ValueError("MCS arms require --reph-arm legacy, --module none, "
                                 "--la-arm/--strain-arm/--cth-arm none and the reparam TAR/decoder")
        self.mcs_arm = mcs_arm
        if mcs_arm != "none":
            # zero-init evidence and a local generator for a; keep the global
            # RNG stream untouched so CTRL and every MCS arm share init weights
            with torch.random.fork_rng():
                self.mcs = MultiScaleMCS(mcs_arm, scales=mcs_scales)
        else:
            self.mcs = None
        from model.layers.midpoint_tar import MID_VARIANTS as MID_TAR_VARIANTS
        if tar_variant in MID_TAR_VARIANTS:
            # Validate before the reph branch: a hyper-TAR arm must not bypass
            # the midpoint TAR's exclusivity contract (reph_arm must be legacy).
            if mid_scale is None:
                raise ValueError("midpoint TAR variants require mid_scale "
                                 "(train-only calibration)")
            if (reph_arm != "legacy" or la_arm != "none" or strain_arm != "none"
                    or cth_arm != "none" or mcs_arm != "none"):
                raise ValueError("midpoint TAR variants require --reph-arm legacy and "
                                 "--la-arm/--strain-arm/--cth-arm/--mcs-arm none")
            if decoder_variant != "reparam" or reparam_mode != "reparam":
                raise ValueError("midpoint TAR variants require reparam on the "
                                 "decoder and the local blocks")
        if self.reph:
            self.tar = MultiScaleHyperTAR(
                (24, 32, 96, 320), dim=64, groups=8,
                family=self.reph["family"], kind=self.reph["kind"],
                rms=self.reph["rms"], dc=self.reph["dc"])
        else:
            self.tar = MultiScaleTAR((24, 32, 96, 320), dim=64,
                                 use_temporal_aux=True, use_dcr_aux=True, use_residual=True,
                                 variant=tar_variant,
                                 return_difference=module in ("difference", "manifold"),
                                 edge_supervision=edge_supervision and tar_variant in MultiScaleTAR.CHANGE_GATE_VARIANTS,
                                 reparam_mode=reparam_mode, mid_scale=mid_scale)
        self.decoder = build_decoder(dim=64, use_aux=True, use_residual=True,
                                     variant=decoder_variant, reparam_mode=reparam_mode)
        self.head = nn.Conv2d(64, 1, 1)
        with torch.random.fork_rng():
            torch.manual_seed(context_seed)
            options = dict(heads=context_heads, head_dim=16) if context_heads != 1 else {}
            if issubclass(context_type, HyperbolicContext):
                options["edge_supervision"] = bool(edge_supervision)
                options["edge_detach"] = edge_detach
                options["prototype_pooling"] = prototype_pooling
                if context_type is ManifoldContext:
                    options["aggregate_mode"] = aggregate_mode
                    options["hra_opt"] = bool(hra_opt)
            if module in ("hyperbolic", "matched", "difference"):
                options["support_mode"] = support
                options["kv_hierarchy"] = kv_hierarchy
                options["freeze_tau"] = freeze_tau
            self.context = context_type(**options)
            self.detail = None
            self.detail_target = detail_target
            if detail_head:
                self.detail = nn.Sequential(nn.Conv2d(32, 64, 1, bias=False),
                                            nn.Conv2d(64, 64, 3, padding=1, padding_mode="replicate",
                                                      groups=64, bias=False),
                                            nn.SiLU(), nn.Conv2d(64, 1, 1))
                nn.init.zeros_(self.detail[-1].weight)
                nn.init.zeros_(self.detail[-1].bias)

    def _decode(self, a, b, return_aux=False):
        features_a, features_b = self.encoder(a), self.encoder(b)
        # the TAR may hand back (fused, difference, edges) when an edge head is on
        result = self.tar(features_a[1:], features_b[1:])
        difference, tar_edges = None, None
        if len(result) == 3:
            tar, difference, tar_edges = result
        elif len(result) == 2:
            tar, difference = result
        else:
            tar = result
        if self.cth is not None:
            deltas = self.cth(features_a[1:], features_b[1:])
            tar = [t + d if d is not None else t for t, d in zip(tar, deltas)]
        if self.mcs is not None:
            deltas = self.mcs(features_a[1:], features_b[1:])
            tar = [t + d if d is not None else t for t, d in zip(tar, deltas)]
        if self.la is not None:
            tar = self.la(tar)
        if self.strain is not None:
            tar = self.strain(tar)
        if self.module in ("difference", "manifold"):
            enhanced, auxiliary = self.context(tar, difference,
                                               return_aux=return_aux and self.training)
        elif self.module in ("hyperbolic", "matched"):
            enhanced, auxiliary = self.context(tar, return_aux=return_aux and self.training)
        else:
            enhanced, auxiliary = self.context(tar)
        if tar_edges is not None:
            auxiliary = dict(auxiliary or {})
            merged = list(auxiliary.get("edge_logits") or ())
            auxiliary["edge_logits"] = tuple(list(tar_edges) + merged)
        detail = self.detail(torch.cat((features_a[0], features_b[0]), 1)) if self.detail is not None else None
        return self.decoder.forward_pyramid(enhanced), auxiliary, detail

    @staticmethod
    def _resize(logits, size):
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)

    def _primary(self, coarse, detail, size):
        primary = self._resize(coarse, size)
        return primary if detail is None else primary + self._resize(detail, size)

    def forward(self, a, b, return_aux=False):
        """Return four probabilities, or raw logits and change-guide supervision."""
        out = self.forward_logits(a, b, return_aux=return_aux)
        if return_aux:
            return out
        return tuple(x.sigmoid() for x in out)

    def forward_logits(self, a, b, return_aux=False):
        """Raw logits at the four supervised scales (single sigmoid outside)."""
        pyramid, auxiliary, detail = self._decode(a, b, return_aux=return_aux)
        coarse = self.head(pyramid[0])
        primary = self._primary(coarse, detail, a.shape[-2:])
        if detail is not None and return_aux:
            auxiliary["detail_logits"] = self._resize(coarse, detail.shape[-2:]) + detail
            auxiliary["detail_target"] = self.detail_target
        logits = (primary, *(self._resize(self.head(feature), a.shape[-2:]) for feature in pyramid[1:]))
        return (logits, auxiliary) if return_aux else logits

    def predict(self, a, b):
        """Return the final change probability without auxiliary prediction heads."""
        pyramid, _, detail = self._decode(a, b)
        logits = self._primary(self.head(pyramid[0]), detail, a.shape[-2:])
        return logits.sigmoid()

    def switch_to_deploy(self):
        self.tar.switch_to_deploy()
        if self.la is not None:
            self.la.switch_to_deploy()
        if self.strain is not None:
            self.strain.switch_to_deploy()
        self.decoder.switch_to_deploy()
        if self.cth is not None:
            self.cth.switch_to_deploy()
        if self.mcs is not None:
            self.mcs.switch_to_deploy()
        # the edge heads are training-only supervision taps; they never take part
        # in the forward pass of the deployed model, so drop them from the budget
        self.tar.edge_head = None
        if hasattr(self.context, "edge_head"):
            self.context.edge_head = None
        return self

    def diagnostics(self):
        return dict(self.context.last_diag)
