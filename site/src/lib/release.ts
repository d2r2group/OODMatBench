// Release facts shown on /about and /submit, kept in one place. Null until they exist: the
// pages then say so instead of linking.

export const RELEASE = {
	paperTitle:
		'OODMatBench: Benchmarking Out-of-Distribution Performance of Machine Learning Models in Materials Science',
	paperUrl: null as string | null,
	zenodoDoi: null as string | null,
	repoUrl: null as string | null,
	/** BibTeX `author` field of the citation (until the paper's author list is final). */
	bibAuthors: 'Schindler, Peter',
	year: 2026
};

/** The BibTeX entry shown on /about, with the benchmark version it cites. */
export function bibtex(benchmarkVersion: string): string {
	const url = RELEASE.paperUrl ?? RELEASE.repoUrl;
	return [
		`@misc{oodmatbench${RELEASE.year},`,
		`  title  = {${RELEASE.paperTitle}},`,
		`  author = {${RELEASE.bibAuthors}},`,
		`  year   = {${RELEASE.year}},`,
		`  note   = {OODMatBench ${benchmarkVersion}${RELEASE.paperUrl ? '' : '; in preparation'}},`,
		...(url ? [`  url    = {${url}},`] : []),
		...(RELEASE.zenodoDoi ? [`  doi    = {${RELEASE.zenodoDoi}},`] : []),
		'}'
	].join('\n');
}
