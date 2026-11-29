import { meta } from '$lib/server/data';

// Every page gets the display conventions (orders, colours, split texts) from meta.json.
export const load = () => ({ meta });
