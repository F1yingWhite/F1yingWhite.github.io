<script lang="ts">
import I18nKey from "@i18n/i18nKey";
import { i18n } from "@i18n/translation";
import Icon from "@iconify/svelte";
import { url } from "@utils/url-utils.ts";
import { onMount } from "svelte";
import type { SearchResult } from "@/global";

const MAX_SEARCH_RESULTS = 15;

let keywordDesktop = "";
let keywordMobile = "";
let lastKeyword = "";
let result: SearchResult[] = [];
let totalMatches = 0;
let isSearching = false;
let hasSearched = false;
let pagefindLoaded = false;
let initialized = false;
let debounceTimer: ReturnType<typeof setTimeout> | null = null;
let searchSeq = 0;
let desktopInput: HTMLInputElement | undefined;
let mobileInput: HTMLInputElement | undefined;

const fakeResult: SearchResult[] = [
	{
		url: url("/"),
		meta: {
			title: "This Is a Fake Search Result",
		},
		excerpt:
			"Because the search cannot work in the <mark>dev</mark> environment.",
	},
	{
		url: url("/"),
		meta: {
			title: "If You Want to Test the Search",
		},
		excerpt: "Try running <mark>npm build && npm preview</mark> instead.",
	},
];

const closePanel = () => {
	const panel = document.getElementById("search-panel");
	panel?.classList.add("float-panel-closed");
};

const togglePanel = () => {
	const panel = document.getElementById("search-panel");
	if (!panel) return;
	const willOpen = panel.classList.contains("float-panel-closed");
	panel.classList.toggle("float-panel-closed");
	if (willOpen) {
		requestAnimationFrame(() => mobileInput?.focus());
	}
};

const setPanelVisibility = (show: boolean, isDesktop: boolean): void => {
	const panel = document.getElementById("search-panel");
	if (!panel || !isDesktop) return;

	if (show) {
		panel.classList.remove("float-panel-closed");
	} else {
		panel.classList.add("float-panel-closed");
	}
};

const clearSearch = (isDesktop: boolean): void => {
	if (debounceTimer) {
		clearTimeout(debounceTimer);
		debounceTimer = null;
	}
	searchSeq += 1;
	if (isDesktop) {
		keywordDesktop = "";
		setPanelVisibility(false, true);
		desktopInput?.focus();
	} else {
		keywordMobile = "";
		mobileInput?.focus();
	}
	lastKeyword = "";
	result = [];
	totalMatches = 0;
	isSearching = false;
	hasSearched = false;
};

const search = async (keyword: string, isDesktop: boolean): Promise<void> => {
	const trimmed = keyword.trim();
	if (!trimmed) {
		searchSeq += 1;
		setPanelVisibility(false, isDesktop);
		result = [];
		totalMatches = 0;
		lastKeyword = "";
		isSearching = false;
		hasSearched = false;
		return;
	}

	if (!initialized) {
		return;
	}

	const currentSeq = ++searchSeq;
	lastKeyword = trimmed;
	isSearching = true;
	setPanelVisibility(true, isDesktop);

	try {
		let searchResults: SearchResult[] = [];
		let matchedTotal = 0;

		if (import.meta.env.PROD && pagefindLoaded && window.pagefind) {
			const response = await window.pagefind.search(trimmed);
			matchedTotal = response.results.length;
			searchResults = await Promise.all(
				response.results
					.slice(0, MAX_SEARCH_RESULTS)
					.map((item) => item.data()),
			);
		} else if (import.meta.env.DEV) {
			searchResults = fakeResult;
			matchedTotal = fakeResult.length;
		} else {
			searchResults = [];
			matchedTotal = 0;
			console.error("Pagefind is not available in production environment.");
		}

		if (currentSeq !== searchSeq) return;

		result = searchResults;
		totalMatches = matchedTotal;
		hasSearched = true;
		setPanelVisibility(true, isDesktop);
	} catch (error) {
		if (currentSeq !== searchSeq) return;
		console.error("Search error:", error);
		result = [];
		totalMatches = 0;
		hasSearched = true;
		setPanelVisibility(true, isDesktop);
	} finally {
		if (currentSeq === searchSeq) {
			isSearching = false;
		}
	}
};

const scheduleSearch = (keyword: string, isDesktop: boolean): void => {
	if (debounceTimer) {
		clearTimeout(debounceTimer);
		debounceTimer = null;
	}

	const trimmed = keyword.trim();
	if (!trimmed) {
		searchSeq += 1;
		result = [];
		totalMatches = 0;
		lastKeyword = "";
		isSearching = false;
		hasSearched = false;
		setPanelVisibility(false, isDesktop);
		return;
	}

	if (!initialized) {
		return;
	}

	lastKeyword = trimmed;
	isSearching = true;
	setPanelVisibility(true, isDesktop);

	debounceTimer = setTimeout(() => {
		debounceTimer = null;
		void search(trimmed, isDesktop);
	}, 200);
};

const handleInputFocus = (): void => {
	const trimmed = keywordDesktop.trim();
	if (!trimmed) return;
	setPanelVisibility(true, true);
	if (!hasSearched && !isSearching) {
		void search(trimmed, true);
	}
};

const handleInputKeydown = (event: KeyboardEvent): void => {
	if (event.key === "Escape") {
		event.preventDefault();
		closePanel();
		(event.currentTarget as HTMLInputElement | null)?.blur();
	}
};

onMount(() => {
	const initializeSearch = () => {
		if (initialized) return;
		initialized = true;
		pagefindLoaded =
			typeof window !== "undefined" &&
			!!window.pagefind &&
			typeof window.pagefind.search === "function";
		if (keywordDesktop.trim()) void search(keywordDesktop, true);
		if (keywordMobile.trim()) void search(keywordMobile, false);
	};

	const handleGlobalKeydown = (event: KeyboardEvent) => {
		if (event.key !== "Escape") return;
		const panel = document.getElementById("search-panel");
		if (panel && !panel.classList.contains("float-panel-closed")) {
			closePanel();
		}
	};

	document.addEventListener("keydown", handleGlobalKeydown);

	const onPagefindReady = () => initializeSearch();
	const onPagefindError = () => {
		console.warn(
			"Pagefind load error event received. Search functionality will be limited.",
		);
		initializeSearch();
	};

	let fallbackTimer: ReturnType<typeof setTimeout> | null = null;
	if (
		import.meta.env.DEV ||
		(typeof window !== "undefined" &&
			!!window.pagefind &&
			typeof window.pagefind.search === "function")
	) {
		initializeSearch();
	} else {
		document.addEventListener("pagefindready", onPagefindReady);
		document.addEventListener("pagefindloaderror", onPagefindError);

		fallbackTimer = setTimeout(() => {
			if (!initialized) {
				initializeSearch();
			}
		}, 2000);
	}

	return () => {
		document.removeEventListener("keydown", handleGlobalKeydown);
		document.removeEventListener("pagefindready", onPagefindReady);
		document.removeEventListener("pagefindloaderror", onPagefindError);
		if (debounceTimer) clearTimeout(debounceTimer);
		if (fallbackTimer) clearTimeout(fallbackTimer);
	};
});
</script>

<!-- search bar for desktop view -->
<div id="search-bar" class="hidden lg:flex relative transition-all items-center h-11 mr-2 rounded-lg
      bg-black/[0.04] hover:bg-black/[0.06] focus-within:bg-black/[0.06]
      dark:bg-white/5 dark:hover:bg-white/10 dark:focus-within:bg-white/10
">
    <Icon icon="material-symbols:search" class="absolute left-3 text-[1.25rem] pointer-events-none transition my-auto text-black/45 dark:text-white/45"></Icon>
    <input
        bind:this={desktopInput}
        placeholder="{i18n(I18nKey.search)}"
        aria-label="{i18n(I18nKey.search)}"
        bind:value={keywordDesktop}
        on:input={() => scheduleSearch(keywordDesktop, true)}
        on:focus={handleInputFocus}
        on:keydown={handleInputKeydown}
        class="transition-all pl-10 pr-8 text-sm bg-transparent outline-0
         h-full w-40 active:w-60 focus:w-60 text-black/85 dark:text-white/90
         placeholder:text-black/45 dark:placeholder:text-white/45"
    >
    {#if keywordDesktop}
        <button
            type="button"
            aria-label="清除搜索"
            on:click={() => clearSearch(true)}
            class="absolute right-1.5 flex items-center justify-center w-7 h-7 rounded-md
                   text-black/45 hover:text-black/80 dark:text-white/45 dark:hover:text-white/85
                   hover:bg-black/5 dark:hover:bg-white/10 transition"
        >
            <Icon icon="material-symbols:close-rounded" class="text-[1.1rem]"></Icon>
        </button>
    {/if}
</div>

<!-- toggle btn for phone/tablet view -->
<button type="button" on:click={togglePanel} aria-label="Search Panel" id="search-switch"
        class="btn-plain scale-animation lg:!hidden rounded-lg w-11 h-11 min-w-[44px] min-h-[44px] active:scale-90">
    <Icon icon="material-symbols:search" class="text-[1.25rem]"></Icon>
</button>

<!-- search panel -->
<div id="search-panel" class="float-panel float-panel-closed search-panel absolute md:w-[30rem]
top-20 left-4 md:left-[unset] right-4 shadow-2xl rounded-2xl p-2">

    <!-- search bar inside panel for phone/tablet -->
    <div id="search-bar-inside" class="flex relative lg:hidden transition-all items-center h-11 rounded-xl
      bg-black/[0.04] hover:bg-black/[0.06] focus-within:bg-black/[0.06]
      dark:bg-white/5 dark:hover:bg-white/10 dark:focus-within:bg-white/10
  ">
        <Icon icon="material-symbols:search" class="absolute left-3 text-[1.25rem] pointer-events-none transition my-auto text-black/45 dark:text-white/45"></Icon>
        <input
            bind:this={mobileInput}
            placeholder="{i18n(I18nKey.search)}"
            aria-label="{i18n(I18nKey.search)}"
            bind:value={keywordMobile}
            on:input={() => scheduleSearch(keywordMobile, false)}
            on:keydown={handleInputKeydown}
            class="pl-10 pr-10 w-full h-full text-sm bg-transparent outline-0
               text-black/85 dark:text-white/90 placeholder:text-black/45 dark:placeholder:text-white/45"
        >
        {#if keywordMobile}
            <button
                type="button"
                aria-label="清除搜索"
                on:click={() => clearSearch(false)}
                class="absolute right-1.5 flex items-center justify-center w-8 h-8 rounded-lg
                       text-black/45 hover:text-black/80 dark:text-white/45 dark:hover:text-white/85
                       hover:bg-black/5 dark:hover:bg-white/10 transition"
            >
                <Icon icon="material-symbols:close-rounded" class="text-[1.15rem]"></Icon>
            </button>
        {/if}
    </div>

    <!-- search status & results -->
    <div aria-live="polite">
        {#if isSearching}
            <div class="flex items-center justify-center gap-2 py-4 px-3 text-sm text-black/60 dark:text-white/60">
                <span class="search-spinner inline-block w-4 h-4 rounded-full border-2 border-current border-t-transparent"></span>
                <span>搜索中...</span>
            </div>
        {:else if result.length > 0}
            {#each result as item}
                <a href={item.url}
                   on:click={closePanel}
                   class="transition first-of-type:mt-2 lg:first-of-type:mt-0 group block
               rounded-xl text-lg px-3 py-2 hover:bg-[var(--btn-plain-bg-hover)] active:bg-[var(--btn-plain-bg-active)]">
                    <div class="transition text-90 inline-flex font-bold group-hover:text-[var(--primary)]">
                        {item.meta.title}<Icon icon="fa6-solid:chevron-right" class="transition text-[0.75rem] translate-x-1 my-auto text-[var(--primary)]"></Icon>
                    </div>
                    <div class="transition text-sm text-black/65 dark:text-white/65">
                        {@html item.excerpt}
                    </div>
                </a>
            {/each}
            {#if totalMatches > result.length}
                <div class="mt-1 pt-2 pb-1 px-3 border-t border-black/[0.06] dark:border-white/[0.08] text-center text-xs text-black/55 dark:text-white/55 tabular-nums">
                    共找到 {totalMatches} 条结果，已显示前 {result.length} 条，可输入更具体关键词缩小范围
                </div>
            {/if}
        {:else if hasSearched && lastKeyword}
            <div class="py-5 px-3 text-center text-sm text-black/60 dark:text-white/60">
                未找到与「<span class="font-medium text-black/80 dark:text-white/85">{lastKeyword}</span>」相关的结果
            </div>
        {/if}
    </div>
</div>

<style>
  input:focus {
    outline: 0;
  }
  .search-panel {
    max-height: calc(100vh - 100px);
    overflow-y: auto;
  }
  .search-spinner {
    animation: search-spin 0.7s linear infinite;
  }
  @keyframes search-spin {
    to {
      transform: rotate(360deg);
    }
  }
</style>
