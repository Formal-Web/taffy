//! Load Taffy XML test fixtures for captured-input recording.

use roxmltree::Document;
use std::{fmt::Debug, path::PathBuf, str::FromStr};
use taffy::prelude::{TaffyMaxContent, TaffyZero};
use taffy::{
    AlignContent, AlignItems, AlignSelf, AvailableSpace, CheapCloneStr, Dimension, GridAutoTracks,
    GridTemplateComponent, GridTemplateTracks, JustifyContent, JustifyItems, LengthPercentage, LengthPercentageAuto,
    Line, Point, Rect, Size, TaffyTree,
};
use taffy_test_helpers::{TestNodeContext, test_measure_function};

fn parse_or_default<T: FromStr<Err: Debug> + Default>(input: Option<&str>) -> T {
    parse_or(input, Default::default())
}

fn parse_or<T: FromStr<Err: Debug>>(input: Option<&str>, fallback: T) -> T {
    input.map(|input| input.parse().unwrap()).unwrap_or(fallback)
}

fn parse_self_alignment(input: Option<&str>) -> Option<AlignSelf> {
    input.filter(|input| !input.trim().eq_ignore_ascii_case("auto")).map(|input| input.parse().unwrap())
}

fn maybe_parse<T: FromStr>(input: Option<&str>) -> Option<T> {
    input.and_then(|input| input.parse().ok())
}

fn construct_tree(input: roxmltree::Node, tree: &mut TaffyTree<TestNodeContext>) -> taffy::NodeId {
    if input.first_element_child().is_some() {
        let tnode = tree.new_with_children(build_style(input), &[]).unwrap();
        for child in input.children().filter(|node| node.is_element()) {
            let child_node = construct_tree(child, tree);
            tree.add_child(tnode, child_node).unwrap();
        }
        tnode
    } else {
        let text_content = input.text().map(|text| text.trim());
        let writing_mode = parse_or_default(input.attribute("writing-mode"));
        let tnode = tree.new_leaf(build_style(input)).unwrap();
        tree.set_node_context(
            tnode,
            text_content.map(|text_content| TestNodeContext::ahem_text(text_content.to_string(), writing_mode)),
        )
        .unwrap();
        tnode
    }
}

/// Lay out a bounded, deterministic sample of XML fixtures from the given
/// top-level fixture groups, invoking `on_layout` once per fixture layout.
pub fn layout_fixtures(groups: &[&str], limit_per_group: usize, mut on_layout: impl FnMut()) {
    let xml_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("xml");
    for group in groups {
        let dir = xml_dir.join(group);
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap_or_else(|error| panic!("failed to read XML fixture group {}: {error}", dir.display()))
            .map(|entry| {
                entry
                    .unwrap_or_else(|error| {
                        panic!("failed to read entry in XML fixture group {}: {error}", dir.display())
                    })
                    .path()
            })
            .filter(|path| path.extension().is_some_and(|ext| ext == "xml"))
            .collect();
        files.sort();
        for path in files.into_iter().take(limit_per_group) {
            let raw_xml = std::fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("failed to read XML fixture {}: {error}", path.display()));
            let document = Document::parse(&raw_xml)
                .unwrap_or_else(|error| panic!("failed to parse XML fixture {}: {error}", path.display()));
            let root = document.root_element();
            let input = root
                .children()
                .find(|node| node.has_tag_name("input"))
                .unwrap_or_else(|| panic!("XML fixture {} has no input element", path.display()));
            let input_root = input
                .first_element_child()
                .unwrap_or_else(|| panic!("XML fixture {} has no input root", path.display()));
            let available_space = root
                .children()
                .find(|node| node.has_tag_name("viewport"))
                .map(|viewport| Size {
                    width: parse_or(viewport.attribute("width"), AvailableSpace::MaxContent),
                    height: parse_or(viewport.attribute("height"), AvailableSpace::MaxContent),
                })
                .unwrap_or(Size::MAX_CONTENT);
            let mut tree = TaffyTree::<TestNodeContext>::new();
            let root_node = construct_tree(input_root, &mut tree);
            tree.compute_layout_with_measure(root_node, available_space, test_measure_function)
                .unwrap_or_else(|error| panic!("failed to lay out XML fixture {}: {error:?}", path.display()));
            on_layout();
        }
    }
}

fn build_style<S: CheapCloneStr>(xnode: roxmltree::Node) -> taffy::Style<S> {
    let grid_template_rows: GridTemplateTracks<S, GridTemplateComponent<S>> =
        parse_or_default(xnode.attribute("grid-template-rows"));
    let grid_template_columns: GridTemplateTracks<S, GridTemplateComponent<S>> =
        parse_or_default(xnode.attribute("grid-template-columns"));

    taffy::Style {
        dummy: std::marker::PhantomData,
        display: parse_or_default(xnode.attribute("display")),
        direction: parse_or_default(xnode.attribute("direction")),
        item_is_table: false,
        item_is_replaced: false,
        item_is_compressible_replaced: false,
        box_sizing: parse_or_default(xnode.attribute("box-sizing")),
        overflow: Point {
            x: parse_or_default(xnode.attribute("overflow-x")),
            y: parse_or_default(xnode.attribute("overflow-y")),
        },
        scrollbar_width: parse_or_default(xnode.attribute("scrollbar-width")),
        contain: parse_or_default(xnode.attribute("contain")),
        float: parse_or_default(xnode.attribute("float")),
        clear: parse_or_default(xnode.attribute("clear")),
        position: parse_or_default(xnode.attribute("position")),

        size: Size {
            width: parse_or(xnode.attribute("width"), Dimension::auto()),
            height: parse_or(xnode.attribute("height"), Dimension::auto()),
        },
        min_size: Size {
            width: parse_or(xnode.attribute("min-width"), LengthPercentageAuto::auto()),
            height: parse_or(xnode.attribute("min-height"), LengthPercentageAuto::auto()),
        },
        max_size: Size {
            width: parse_or(xnode.attribute("max-width"), LengthPercentageAuto::auto()),
            height: parse_or(xnode.attribute("max-height"), LengthPercentageAuto::auto()),
        },
        inset: Rect {
            top: parse_or(xnode.attribute("top"), LengthPercentageAuto::auto()),
            left: parse_or(xnode.attribute("left"), LengthPercentageAuto::auto()),
            bottom: parse_or(xnode.attribute("bottom"), LengthPercentageAuto::auto()),
            right: parse_or(xnode.attribute("right"), LengthPercentageAuto::auto()),
        },
        margin: Rect {
            top: parse_or(xnode.attribute("margin-top"), LengthPercentageAuto::ZERO),
            left: parse_or(xnode.attribute("margin-left"), LengthPercentageAuto::ZERO),
            bottom: parse_or(xnode.attribute("margin-bottom"), LengthPercentageAuto::ZERO),
            right: parse_or(xnode.attribute("margin-right"), LengthPercentageAuto::ZERO),
        },
        padding: Rect {
            top: parse_or(xnode.attribute("padding-top"), LengthPercentage::ZERO),
            left: parse_or(xnode.attribute("padding-left"), LengthPercentage::ZERO),
            bottom: parse_or(xnode.attribute("padding-bottom"), LengthPercentage::ZERO),
            right: parse_or(xnode.attribute("padding-right"), LengthPercentage::ZERO),
        },
        border: Rect {
            top: parse_or(xnode.attribute("border-top"), LengthPercentage::ZERO),
            left: parse_or(xnode.attribute("border-left"), LengthPercentage::ZERO),
            bottom: parse_or(xnode.attribute("border-bottom"), LengthPercentage::ZERO),
            right: parse_or(xnode.attribute("border-right"), LengthPercentage::ZERO),
        },
        gap: Size {
            width: parse_or(xnode.attribute("column-gap"), LengthPercentage::ZERO),
            height: parse_or(xnode.attribute("row-gap"), LengthPercentage::ZERO),
        },

        aspect_ratio: maybe_parse(xnode.attribute("aspect-ratio")),
        align_items: parse_or(xnode.attribute("align-items"), AlignItems::NORMAL),
        align_self: parse_self_alignment(xnode.attribute("align-self")),
        justify_items: parse_or(xnode.attribute("justify-items"), JustifyItems::NORMAL),
        justify_self: parse_self_alignment(xnode.attribute("justify-self")),
        align_content: parse_or(xnode.attribute("align-content"), AlignContent::NORMAL),
        justify_content: parse_or(xnode.attribute("justify-content"), JustifyContent::NORMAL),

        text_align: parse_or_default(xnode.attribute("text-align")),
        flex_direction: parse_or_default(xnode.attribute("flex-direction")),
        flex_wrap: parse_or_default(xnode.attribute("flex-wrap")),
        #[cfg(feature = "flexbox_balance")]
        flex_line_count: parse_or(xnode.attribute("flex-line-count"), 1),
        flex_grow: parse_or(xnode.attribute("flex-grow"), 0.0),
        flex_shrink: parse_or(xnode.attribute("flex-shrink"), 1.0),
        flex_basis: parse_or(xnode.attribute("flex-basis"), Dimension::auto()),

        grid_auto_flow: parse_or_default(xnode.attribute("grid-auto-flow")),
        #[cfg(feature = "grid_lanes")]
        grid_lanes_direction: parse_or_default(xnode.attribute("grid-lanes-direction")),
        #[cfg(feature = "grid_lanes")]
        fit_tolerance: parse_or_default(xnode.attribute("fit-tolerance")),

        grid_template_rows: grid_template_rows.tracks,
        grid_template_row_names: grid_template_rows.line_names,

        grid_template_columns: grid_template_columns.tracks,
        grid_template_column_names: grid_template_columns.line_names,

        // TODO
        grid_auto_rows: parse_or_default::<GridAutoTracks>(xnode.attribute("grid-auto-rows")).0,
        grid_auto_columns: parse_or_default::<GridAutoTracks>(xnode.attribute("grid-auto-columns")).0,
        grid_template_areas: Default::default(),

        grid_row: Line {
            start: parse_or_default(xnode.attribute("grid-row-start")),
            end: parse_or_default(xnode.attribute("grid-row-end")),
        },
        grid_column: Line {
            start: parse_or_default(xnode.attribute("grid-column-start")),
            end: parse_or_default(xnode.attribute("grid-column-end")),
        },
    }
}
