import katex from "katex";
import { visit } from "unist-util-visit";

function escapeHtml(text) {
	return text
		.replace(/&/g, "&amp;")
		.replace(/</g, "&lt;")
		.replace(/>/g, "&gt;")
		.replace(/"/g, "&quot;")
		.replace(/'/g, "&#39;");
}

function renderNodeToHtml(node) {
	if (!node) return "";

	switch (node.type) {
		case "text":
			return escapeHtml(node.value ?? "");
		case "inlineMath":
		case "math":
			return katex.renderToString(node.value ?? "", {
				throwOnError: false,
				displayMode: false,
				output: "html",
			});
		case "inlineCode":
			return `<code>${escapeHtml(node.value ?? "")}</code>`;
		case "strong":
			return `<strong>${renderChildrenToHtml(node)}</strong>`;
		case "emphasis":
			return `<em>${renderChildrenToHtml(node)}</em>`;
		case "delete":
			return `<del>${renderChildrenToHtml(node)}</del>`;
		case "break":
			return " ";
		case "link":
			// TOC entries are already wrapped in <a>, so avoid nested <a> tags.
			return renderChildrenToHtml(node);
		default:
			if (Array.isArray(node.children)) {
				return renderChildrenToHtml(node);
			}
			if (typeof node.value === "string") {
				return escapeHtml(node.value);
			}
			return "";
	}
}

function renderChildrenToHtml(node) {
	if (!Array.isArray(node.children)) return "";
	return node.children.map(renderNodeToHtml).join("");
}

export function remarkTocHeadings() {
	return (tree, { data }) => {
		const tocHeadingsHtml = [];
		visit(tree, "heading", (node) => {
			tocHeadingsHtml.push(renderChildrenToHtml(node).trim());
		});
		data.astro.frontmatter.tocHeadingsHtml = tocHeadingsHtml;
	};
}
