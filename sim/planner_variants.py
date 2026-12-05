"""Identities shared by custom replay and the official nuPlan adapter."""

from enum import Enum


class PlannerVariant(str, Enum):
    HAE_SYNC = 'hae'
    HAE_ASYNC = 'async_hae'
    NO_HAE = 'no_hae'
    SSC = 'ssc'

    def __str__(self):
        return self.value

    @property
    def label(self):
        return {self.HAE_SYNC: 'HAE-Sync', self.HAE_ASYNC: 'HAE-Async',
                self.NO_HAE: 'No HAE', self.SSC: 'SSC'}[self]

    @property
    def runner_name(self):
        return f'HAENuPlanPlanner[{self.value}]'

    def planner_class(self):
        from coupled_planner import CoupledSingleStage, CoupledSingleStageHAE
        from async_coupled_planner import CoupledAsyncHAE
        from ssc_planner import SSCPlanner

        return {self.HAE_SYNC: CoupledSingleStageHAE, self.HAE_ASYNC: CoupledAsyncHAE,
                self.NO_HAE: CoupledSingleStage, self.SSC: SSCPlanner}[self]


_RESULT_VARIANTS = {variant.value: variant for variant in PlannerVariant}
_RESULT_VARIANTS.update({'Coupled + HAE': PlannerVariant.HAE_SYNC, 'Coupled + async HAE': PlannerVariant.HAE_ASYNC,
                         'Coupled, no HAE': PlannerVariant.NO_HAE})


def planner_label(result_key):
    """Display a replay or synthetic archive key without rewriting the underlying result."""
    variant = _RESULT_VARIANTS.get(result_key)
    return variant.label if variant is not None else result_key