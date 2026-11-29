import { caveats, ranks } from '$lib/server/data';

// The caveats of the CIs and the headline, and Kendall τ_b of each ranking vs the random-split one
// (headline: group "all OOD").
export const load = () => ({ caveats, tau: ranks.tau });
