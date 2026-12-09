<script lang="ts">
import I18nKey from "@i18n/i18nKey";
import { i18n } from "@i18n/translation";
import Icon from "@iconify/svelte";
import { getDefaultHue, getHue, setHue } from "@utils/setting-utils";

let hue = getHue();
const defaultHue = getDefaultHue();

function resetHue() {
	hue = getDefaultHue();
	setHue(hue);
}

function handleHueInput() {
	if (hue || hue === 0) {
		setHue(hue);
	}
}
</script>

<div id="display-setting" class="float-panel float-panel-closed absolute transition-all w-[min(20rem,calc(100vw-2rem))] right-4 px-4 py-4">
    <div class="flex flex-row gap-2 mb-3 items-center justify-between">
        <div class="flex gap-2 items-center font-bold text-lg text-neutral-900 dark:text-neutral-100 transition relative ml-3
            before:w-1 before:h-4 before:rounded-md before:bg-[var(--primary)]
            before:absolute before:-left-3 before:top-1/2 before:-translate-y-1/2"
        >
            {i18n(I18nKey.themeColor)}
            <button type="button" aria-label="Reset to Default"
                    disabled={hue === defaultHue}
                    tabindex={hue === defaultHue ? -1 : 0}
                    aria-hidden={hue === defaultHue}
                    class="btn-regular w-8 h-8 min-w-[32px] min-h-[32px] rounded-md active:scale-90 will-change-transform"
                    class:opacity-0={hue === defaultHue} class:pointer-events-none={hue === defaultHue} on:click={resetHue}>
                <div class="text-[var(--btn-content)]">
                    <Icon icon="fa6-solid:arrow-rotate-left" class="text-[0.875rem]"></Icon>
                </div>
            </button>
        </div>
        <div class="flex gap-1">
            <div id="hueValue" class="transition bg-[var(--btn-regular-bg)] w-10 h-8 rounded-md flex justify-center
            font-bold text-sm items-center text-[var(--btn-content)]">
                {hue}
            </div>
        </div>
    </div>
    <div class="color-slider-track w-full h-6 rounded overflow-hidden select-none flex items-center">
        <input aria-label={i18n(I18nKey.themeColor)} type="range" min="0" max="360" bind:value={hue}
               on:input={handleHueInput}
               class="slider w-full h-full m-0" id="colorSlider" step="5">
    </div>
</div>


<style lang="stylus">
    #display-setting
      .color-slider-track
        background-image var(--color-selection-bar)
        transition background-image 0.15s ease-in-out

      input[type="range"]
        -webkit-appearance none
        appearance none
        display block
        height 1.5rem
        margin 0
        background transparent
        cursor pointer

        /* Input Thumb */
        &::-webkit-slider-thumb
          -webkit-appearance none
          height 1.125rem
          width 0.5rem
          border-radius 0.1875rem
          background rgba(255, 255, 255, 0.85)
          box-shadow 0 0 0 1px rgba(0, 0, 0, 0.2)
          &:hover
            background rgba(255, 255, 255, 0.95)
          &:active
            background rgba(255, 255, 255, 0.75)

        &::-moz-range-thumb
          -webkit-appearance none
          height 1.125rem
          width 0.5rem
          border-radius 0.1875rem
          border-width 0
          background rgba(255, 255, 255, 0.85)
          box-shadow 0 0 0 1px rgba(0, 0, 0, 0.2)
          &:hover
            background rgba(255, 255, 255, 0.95)
          &:active
            background rgba(255, 255, 255, 0.75)

        &::-ms-thumb
          -webkit-appearance none
          height 1.125rem
          width 0.5rem
          border-radius 0.1875rem
          background rgba(255, 255, 255, 0.85)
          box-shadow 0 0 0 1px rgba(0, 0, 0, 0.2)
          &:hover
            background rgba(255, 255, 255, 0.95)
          &:active
            background rgba(255, 255, 255, 0.75)

</style>
