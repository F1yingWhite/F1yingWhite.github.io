import type { CollectionEntry } from "astro:content";
import {
	COLLECTION_DEFS,
	type CollectionDef,
	HOME_HIDDEN_SLUGS,
} from "../data/collections";
import { getSortedPosts } from "./content-utils";
import { url } from "./url-utils";

export interface ResolvedCollection extends CollectionDef {
	url: string;
	posts: CollectionEntry<"posts">[];
	previewPosts: CollectionEntry<"posts">[];
	count: number;
	latestDate: Date;
	firstPost: CollectionEntry<"posts">;
}

export interface CollectionContext {
	collection: ResolvedCollection;
	index: number;
	prev?: CollectionEntry<"posts">;
	next?: CollectionEntry<"posts">;
}

export type HomeFeedItem =
	| {
			kind: "collection";
			collection: ResolvedCollection;
			latestDate: Date;
			sortKey: string;
	  }
	| {
			kind: "post";
			entry: CollectionEntry<"posts">;
			latestDate: Date;
			sortKey: string;
	  };

export function getCollectionUrl(id: string): string {
	return url(`/collections/${id}/`);
}

export function matchCollectionDef(slug: string): CollectionDef | undefined {
	const normalized = slug.toLowerCase();
	return COLLECTION_DEFS.find((def) => {
		if (def.exactSlugs?.some((s) => s.toLowerCase() === normalized)) {
			return true;
		}
		if (def.slugPrefixes?.some((p) => normalized.startsWith(p.toLowerCase()))) {
			return true;
		}
		return false;
	});
}

export function extractChapterOrder(slug: string, title: string): number {
	const basename = slug.split("/").pop() ?? slug;
	const slugMatch = basename.match(/^(\d+)(?:[-_\s]|$)/);
	if (slugMatch) {
		return Number.parseInt(slugMatch[1], 10);
	}
	const titleMatch = title.match(/(?:^|\s)(\d{1,3})\s*[｜|·.]/);
	if (titleMatch) {
		return Number.parseInt(titleMatch[1], 10);
	}
	return 9999;
}

function buildPreviewPosts(
	posts: CollectionEntry<"posts">[],
	sort: CollectionDef["sort"],
): CollectionEntry<"posts">[] {
	if (posts.length <= 3) return posts;
	if (sort === "date-desc") return posts.slice(0, 3);
	// For ordered courses: show the intro chapter plus the two latest chapters
	const picked: CollectionEntry<"posts">[] = [posts[0]];
	for (const candidate of [posts[posts.length - 2], posts[posts.length - 1]]) {
		if (candidate && !picked.some((p) => p.slug === candidate.slug)) {
			picked.push(candidate);
		}
	}
	return picked;
}

export async function getResolvedCollections(): Promise<ResolvedCollection[]> {
	const allPosts = await getSortedPosts();
	const grouped = new Map<string, CollectionEntry<"posts">[]>();

	for (const def of COLLECTION_DEFS) {
		grouped.set(def.id, []);
	}

	for (const post of allPosts) {
		const def = matchCollectionDef(post.slug);
		if (def) {
			grouped.get(def.id)?.push(post);
		}
	}

	const resolved: ResolvedCollection[] = [];
	for (const def of COLLECTION_DEFS) {
		const entries = grouped.get(def.id) ?? [];
		if (entries.length === 0) continue;

		const sorted = [...entries].sort((a, b) => {
			if (def.sort === "chapter-asc") {
				const oa = extractChapterOrder(a.slug, a.data.title);
				const ob = extractChapterOrder(b.slug, b.data.title);
				if (oa !== ob) return oa - ob;
				return a.slug.localeCompare(b.slug, "zh-CN");
			}
			const ta = new Date(a.data.published).getTime();
			const tb = new Date(b.data.published).getTime();
			if (ta !== tb) return tb - ta;
			return a.data.title.localeCompare(b.data.title, "zh-CN");
		});

		const latestTime = Math.max(
			...sorted.map((p) => new Date(p.data.published).getTime()),
		);
		resolved.push({
			...def,
			url: getCollectionUrl(def.id),
			posts: sorted,
			previewPosts: buildPreviewPosts(sorted, def.sort),
			count: sorted.length,
			latestDate: new Date(latestTime),
			firstPost: sorted[0],
		});
	}

	return resolved;
}

export async function getCollectionContextForSlug(
	slug: string,
): Promise<CollectionContext | null> {
	const normalized = slug.toLowerCase();
	const collections = await getResolvedCollections();
	for (const collection of collections) {
		const index = collection.posts.findIndex(
			(p) => p.slug.toLowerCase() === normalized,
		);
		if (index >= 0) {
			return {
				collection,
				index,
				prev: index > 0 ? collection.posts[index - 1] : undefined,
				next:
					index < collection.posts.length - 1
						? collection.posts[index + 1]
						: undefined,
			};
		}
	}
	return null;
}

export async function getHomeFeedStats(): Promise<{
	totalPosts: number;
	collectionCount: number;
	foldedPostCount: number;
	standaloneCount: number;
}> {
	const [allPosts, collections] = await Promise.all([
		getSortedPosts(),
		getResolvedCollections(),
	]);
	const foldedPostCount = collections.reduce((acc, c) => acc + c.count, 0);
	const standaloneCount = allPosts.filter(
		(p) =>
			!matchCollectionDef(p.slug) &&
			!HOME_HIDDEN_SLUGS.has(p.slug.toLowerCase()),
	).length;

	return {
		totalPosts: allPosts.length,
		collectionCount: collections.length,
		foldedPostCount,
		standaloneCount,
	};
}

export async function getHomeFeedItems(): Promise<HomeFeedItem[]> {
	const [allPosts, collections] = await Promise.all([
		getSortedPosts(),
		getResolvedCollections(),
	]);

	const items: HomeFeedItem[] = [];

	for (const collection of collections) {
		items.push({
			kind: "collection",
			collection,
			latestDate: collection.latestDate,
			sortKey: collection.title,
		});
	}

	for (const entry of allPosts) {
		const slugLower = entry.slug.toLowerCase();
		if (matchCollectionDef(entry.slug)) continue;
		if (HOME_HIDDEN_SLUGS.has(slugLower)) continue;
		items.push({
			kind: "post",
			entry,
			latestDate: new Date(entry.data.published),
			sortKey: entry.data.title,
		});
	}

	items.sort((a, b) => {
		const diff = b.latestDate.getTime() - a.latestDate.getTime();
		if (diff !== 0) return diff;
		return a.sortKey.localeCompare(b.sortKey, "zh-CN");
	});

	return items;
}
