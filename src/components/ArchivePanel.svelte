<script lang="ts">
import { onMount } from "svelte";
import { siteConfig } from "../config";
import I18nKey from "../i18n/i18nKey";
import { i18n } from "../i18n/translation";
import type { PostForList as Post } from "../utils/content-utils";
import { getPostUrlBySlug, url } from "../utils/url-utils";

export let tags: string[] = [];
export let categories: string[] = [];
export let sortedPosts: Post[] = [];

const isZh = siteConfig.lang.toLowerCase().startsWith("zh");

interface Group {
	year: number;
	posts: Post[];
}

let uncategorized = false;
let groups: Group[] = [];
let matchedCount = 0;
let initialized = false;

$: hasActiveFilter = tags.length > 0 || categories.length > 0 || uncategorized;

function toDate(value: Date | string): Date {
	return value instanceof Date ? value : new Date(value);
}

function formatDate(date: Date | string) {
	const d = toDate(date);
	const month = (d.getMonth() + 1).toString().padStart(2, "0");
	const day = d.getDate().toString().padStart(2, "0");
	return `${month}-${day}`;
}

function formatTag(tagList: string[]) {
	return tagList.map((t) => `#${t}`).join(" ");
}

function recomputeGroups() {
	let filteredPosts: Post[] = sortedPosts;

	if (tags.length > 0) {
		filteredPosts = filteredPosts.filter(
			(post) =>
				Array.isArray(post.data.tags) &&
				post.data.tags.some((tag) => tags.includes(tag)),
		);
	}

	if (categories.length > 0) {
		filteredPosts = filteredPosts.filter(
			(post) =>
				post.data.category && categories.includes(post.data.category.trim()),
		);
	}

	if (uncategorized) {
		filteredPosts = filteredPosts.filter(
			(post) => !post.data.category || post.data.category.trim() === "",
		);
	}

	matchedCount = filteredPosts.length;

	const grouped = filteredPosts.reduce(
		(acc, post) => {
			const year = toDate(post.data.published).getFullYear();
			if (!acc[year]) {
				acc[year] = [];
			}
			acc[year].push(post);
			return acc;
		},
		{} as Record<number, Post[]>,
	);

	const groupedPostsArray = Object.keys(grouped).map((yearStr) => ({
		year: Number.parseInt(yearStr, 10),
		posts: grouped[Number.parseInt(yearStr, 10)],
	}));

	groupedPostsArray.sort((a, b) => b.year - a.year);

	groups = groupedPostsArray;
}

function syncUrl() {
	const params = new URLSearchParams();
	for (const cat of categories) {
		params.append("category", cat);
	}
	for (const tag of tags) {
		params.append("tag", tag);
	}
	if (uncategorized) {
		params.set("uncategorized", "true");
	}
	const query = params.toString();
	const nextUrl = query ? `${url("/archive/")}?${query}` : url("/archive/");
	window.history.replaceState({}, "", nextUrl);
}

function clearFilters() {
	tags = [];
	categories = [];
	uncategorized = false;
	syncUrl();
	recomputeGroups();
}

function removeCategory(cat: string) {
	categories = categories.filter((c) => c !== cat);
	syncUrl();
	recomputeGroups();
}

function removeTag(tag: string) {
	tags = tags.filter((t) => t !== tag);
	syncUrl();
	recomputeGroups();
}

function removeUncategorized() {
	uncategorized = false;
	syncUrl();
	recomputeGroups();
}

function loadFiltersFromUrl() {
	if (typeof window === "undefined") return;
	const params = new URLSearchParams(window.location.search);
	tags = params.has("tag") ? params.getAll("tag").filter(Boolean) : [];
	categories = params.has("category")
		? params.getAll("category").filter(Boolean)
		: [];
	const uncategorizedParam = params.get("uncategorized");
	uncategorized = uncategorizedParam === "true" || uncategorizedParam === "1";
	recomputeGroups();
	initialized = true;
}

recomputeGroups();

onMount(() => {
	loadFiltersFromUrl();
	window.addEventListener("popstate", loadFiltersFromUrl);
	return () => {
		window.removeEventListener("popstate", loadFiltersFromUrl);
	};
});
</script>

<div class="card-base px-4 sm:px-8 py-6">
    {#if hasActiveFilter}
        <div
            class="mb-4 pb-4 border-b border-dashed border-[var(--line-divider)] flex flex-wrap items-center justify-between gap-3"
            role="region"
            aria-label={isZh ? "当前筛选条件" : "Active filters"}
        >
            <div class="flex flex-wrap items-center gap-2 min-w-0">
                <span class="text-sm font-medium text-black/60 dark:text-white/60 shrink-0">
                    {isZh ? "当前筛选：" : "Filtered by:"}
                </span>

                {#each categories as cat}
                    <span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-sm font-medium bg-[var(--btn-regular-bg)] text-[var(--btn-content)] dark:text-white/90">
                        <span>{i18n(I18nKey.categories)}: {cat}</span>
                        <button
                            type="button"
                            on:click={() => removeCategory(cat)}
                            aria-label={isZh ? `移除分类 ${cat}` : `Remove category ${cat}`}
                            class="ml-0.5 w-5 h-5 rounded-md inline-flex items-center justify-center hover:bg-black/10 dark:hover:bg-white/15 transition"
                        >
                            ×
                        </button>
                    </span>
                {/each}

                {#if uncategorized}
                    <span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-sm font-medium bg-[var(--btn-regular-bg)] text-[var(--btn-content)] dark:text-white/90">
                        <span>{i18n(I18nKey.uncategorized)}</span>
                        <button
                            type="button"
                            on:click={removeUncategorized}
                            aria-label={isZh ? "移除未分类筛选" : "Remove uncategorized filter"}
                            class="ml-0.5 w-5 h-5 rounded-md inline-flex items-center justify-center hover:bg-black/10 dark:hover:bg-white/15 transition"
                        >
                            ×
                        </button>
                    </span>
                {/if}

                {#each tags as tag}
                    <span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-sm font-medium bg-[var(--btn-regular-bg)] text-[var(--btn-content)] dark:text-white/90">
                        <span>#{tag}</span>
                        <button
                            type="button"
                            on:click={() => removeTag(tag)}
                            aria-label={isZh ? `移除标签 ${tag}` : `Remove tag ${tag}`}
                            class="ml-0.5 w-5 h-5 rounded-md inline-flex items-center justify-center hover:bg-black/10 dark:hover:bg-white/15 transition"
                        >
                            ×
                        </button>
                    </span>
                {/each}

                <span class="text-sm text-black/60 dark:text-white/60 tabular-nums">
                    {isZh ? `共 ${matchedCount} ${i18n(matchedCount === 1 ? I18nKey.postCount : I18nKey.postsCount)}` : `${matchedCount} ${i18n(matchedCount === 1 ? I18nKey.postCount : I18nKey.postsCount)}`}
                </span>
            </div>

            <button
                type="button"
                on:click={clearFilters}
                class="btn-regular rounded-lg px-3 py-1.5 text-sm font-medium active:scale-95 min-h-[2.25rem] shrink-0"
            >
                {isZh ? "清除筛选" : "Clear filter"}
            </button>
        </div>
    {/if}

    {#if initialized && groups.length === 0}
        <div class="py-12 px-4 text-center flex flex-col items-center gap-3">
            <div class="text-base font-bold text-black/80 dark:text-white/80">
                {isZh ? "没有找到符合条件的文章" : "No matching posts found"}
            </div>
            <p class="text-sm text-black/60 dark:text-white/60">
                {hasActiveFilter
                    ? (isZh ? "可以清除当前筛选条件，查看全部归档文章。" : "Clear the active filters to browse all archived posts.")
                    : (isZh ? "暂时还没有可显示的归档文章。" : "There are no published posts yet.")}
            </p>
            {#if hasActiveFilter}
                <button
                    type="button"
                    on:click={clearFilters}
                    class="btn-regular rounded-lg px-4 py-2 text-sm font-medium active:scale-95 mt-1"
                >
                    {isZh ? "清除筛选" : "Clear filter"}
                </button>
            {/if}
        </div>
    {:else}
        {#each groups as group}
            <div>
                <div class="flex flex-row w-full items-center h-[3.75rem]">
                    <div class="w-[18%] sm:w-[15%] md:w-[10%] transition text-2xl font-bold text-right text-75 tabular-nums">
                        {group.year}
                    </div>
                    <div class="w-[12%] sm:w-[15%] md:w-[10%]">
                        <div
                                class="h-3 w-3 bg-none rounded-full outline outline-[var(--primary)] mx-auto
                      -outline-offset-[2px] z-50 outline-3"
                        ></div>
                    </div>
                    <div class="w-[70%] sm:w-[70%] md:w-[80%] transition text-left text-black/60 dark:text-white/60">
                        {group.posts.length} {i18n(group.posts.length === 1 ? I18nKey.postCount : I18nKey.postsCount)}
                    </div>
                </div>

                {#each group.posts as post}
                    <a
                            href={getPostUrlBySlug(post.slug)}
                            aria-label={post.data.title}
                            class="group btn-plain !block min-h-[2.75rem] py-2 sm:py-1.5 w-full rounded-lg hover:text-[initial]"
                    >
                        <div class="flex flex-row justify-start items-center min-h-[1.75rem]">
                            <!-- date -->
                            <div class="w-[18%] sm:w-[15%] md:w-[10%] transition text-sm text-right text-black/60 dark:text-white/60 shrink-0 tabular-nums">
                                {formatDate(post.data.published)}
                            </div>

                            <!-- dot and line -->
                            <div class="w-[12%] sm:w-[15%] md:w-[10%] relative dash-line self-stretch flex items-center shrink-0">
                                <div
                                        class="transition-all mx-auto w-1 h-1 rounded group-hover:h-5
                           bg-[oklch(0.5_0.05_var(--hue))] group-hover:bg-[var(--primary)]
                           outline outline-4 z-50
                           outline-[var(--card-bg)]
                           group-hover:outline-[var(--btn-plain-bg-hover)]
                           group-active:outline-[var(--btn-plain-bg-active)]"
                                ></div>
                            </div>

                            <!-- post title -->
                            <div
                                    class="w-[70%] sm:w-[70%] md:max-w-[65%] md:w-[65%] text-left font-bold
                         group-hover:translate-x-1 transition-all group-hover:text-[var(--primary)]
                         text-75 pr-2 sm:pr-6 md:pr-8 whitespace-normal line-clamp-2 sm:line-clamp-1 leading-snug"
                            >
                                {post.data.title}
                            </div>

                            <!-- tag list -->
                            <div
                                    class="hidden md:block md:w-[15%] text-left text-sm transition
                         whitespace-nowrap overflow-ellipsis overflow-hidden text-black/60 dark:text-white/60"
                            >
                                {formatTag(post.data.tags)}
                            </div>
                        </div>
                    </a>
                {/each}
            </div>
        {/each}
    {/if}
</div>
