"""Focused Streamlit UI for explicitly managed generation presets."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Literal

import streamlit as st

from app.models.schema import VideoParams
from app.services import generation_presets


PresetContext = Literal["single", "batch"]


def list_named_presets():
    return generation_presets.list_presets()


def save_named_preset(
    name: str, params: VideoParams, *, overwrite: bool = False
):
    return generation_presets.save_preset(name, params, overwrite=overwrite)


def rename_named_preset(old_name: str, new_name: str):
    return generation_presets.rename_preset(old_name, new_name)


def delete_named_preset(name: str) -> None:
    generation_presets.delete_preset(name)


def set_default_named_preset(name: str | None) -> None:
    generation_presets.set_default_name(name)


def queue_preset_application(
    name: str,
    context: PresetContext,
    state: MutableMapping | None = None,
) -> None:
    target = st.session_state if state is None else state
    preset = generation_presets.get_preset(name)
    target["named_generation_preset_payload"] = preset.params
    target["named_generation_preset_context"] = context
    target["named_generation_preset_name"] = preset.name


def take_startup_preset(
    state: MutableMapping, *, restore_pending: bool = False
) -> tuple[str | None, dict | None]:
    """Choose one startup payload using restore > named > import > default."""
    marker = "generation_preset_workflow_initialized"
    if restore_pending:
        state.pop("named_generation_preset_payload", None)
        state.pop("settings_preset_payload", None)
        state[marker] = True
        return "restore", None

    named = state.pop("named_generation_preset_payload", None)
    if named:
        state.pop("settings_preset_payload", None)
        state[marker] = True
        return "named", dict(named)

    imported = state.pop("settings_preset_payload", None)
    if imported:
        state[marker] = True
        return "import", dict(imported)

    if state.get(marker):
        return None, None
    state[marker] = True
    default_name = generation_presets.get_default_name()
    if not default_name:
        return None, None
    try:
        return "default", generation_presets.get_preset(default_name).params
    except generation_presets.PresetError:
        return None, None


def _flash(kind: str, message: str) -> None:
    st.session_state["generation_preset_message"] = (kind, message)


def _rerun_with_message(kind: str, message: str) -> None:
    _flash(kind, message)
    st.rerun()


def render_generation_preset_panel(
    params: VideoParams, *, context: PresetContext
) -> None:
    """Render named preset CRUD. Merely editing controls never persists a preset."""
    key = f"generation_preset_{context}"
    with st.expander("参数预设（手动保存）", expanded=False):
        st.caption("只有点击保存或更新按钮时才会写入；主题、文案和本地素材不会保存。")
        message = st.session_state.pop("generation_preset_message", None)
        if message:
            getattr(st, message[0])(message[1])

        presets = list_named_presets()
        names = [item.name for item in presets]
        default_name = generation_presets.get_default_name()
        selected = st.selectbox(
            "已有预设",
            names,
            index=0 if names else None,
            placeholder="还没有保存的预设",
            key=f"{key}_selected",
        )

        if selected:
            st.caption(f"当前默认：{default_name or '未设置'}")
            apply_col, default_col, update_col = st.columns(3)
            if apply_col.button("应用", key=f"{key}_apply", use_container_width=True):
                queue_preset_application(selected, context)
                _rerun_with_message("success", f"已应用预设：{selected}")
            default_label = "取消默认" if selected == default_name else "设为默认"
            if default_col.button(
                default_label, key=f"{key}_default", use_container_width=True
            ):
                set_default_named_preset(None if selected == default_name else selected)
                _rerun_with_message("success", "默认预设已更新")
            if update_col.button(
                "更新预设", key=f"{key}_update", use_container_width=True
            ):
                st.session_state[f"{key}_confirm_update"] = selected
                st.rerun()

            rename_value = st.text_input(
                "重命名为", value=selected, key=f"{key}_rename_value"
            )
            rename_col, delete_col = st.columns(2)
            if rename_col.button(
                "重命名", key=f"{key}_rename", use_container_width=True
            ):
                try:
                    rename_named_preset(selected, rename_value)
                except generation_presets.PresetError as exc:
                    st.error(str(exc))
                else:
                    _rerun_with_message("success", f"已重命名为：{rename_value.strip()}")
            if delete_col.button(
                "删除", key=f"{key}_delete", use_container_width=True
            ):
                st.session_state[f"{key}_confirm_delete"] = selected
                st.rerun()

        new_name = st.text_input("新预设名称", key=f"{key}_new_name")
        if st.button(
            "保存为预设", key=f"{key}_save", type="primary", use_container_width=True
        ):
            try:
                save_named_preset(new_name, params)
            except generation_presets.PresetConflictError:
                st.session_state[f"{key}_confirm_overwrite"] = new_name.strip()
                st.rerun()
            except generation_presets.PresetError as exc:
                st.error(str(exc))
            else:
                _rerun_with_message("success", f"已保存预设：{new_name.strip()}")

        overwrite_name = st.session_state.get(f"{key}_confirm_overwrite")
        update_name = st.session_state.get(f"{key}_confirm_update")
        delete_name = st.session_state.get(f"{key}_confirm_delete")
        if overwrite_name or update_name:
            target_name = overwrite_name or update_name
            st.warning(f'“{target_name}”已存在，确认用当前参数覆盖吗？')
            confirm_col, cancel_col = st.columns(2)
            if confirm_col.button(
                "确认覆盖", key=f"{key}_confirm_overwrite_button", use_container_width=True
            ):
                save_named_preset(target_name, params, overwrite=True)
                st.session_state.pop(f"{key}_confirm_overwrite", None)
                st.session_state.pop(f"{key}_confirm_update", None)
                _rerun_with_message("success", f"已更新预设：{target_name}")
            if cancel_col.button(
                "取消", key=f"{key}_cancel_overwrite", use_container_width=True
            ):
                st.session_state.pop(f"{key}_confirm_overwrite", None)
                st.session_state.pop(f"{key}_confirm_update", None)
                st.rerun()
        if delete_name:
            suffix = "（它当前是默认预设）" if delete_name == default_name else ""
            st.warning(f'确认删除预设“{delete_name}”{suffix}？')
            confirm_col, cancel_col = st.columns(2)
            if confirm_col.button(
                "确认删除", key=f"{key}_confirm_delete_button", use_container_width=True
            ):
                delete_named_preset(delete_name)
                st.session_state.pop(f"{key}_confirm_delete", None)
                _rerun_with_message("success", f"已删除预设：{delete_name}")
            if cancel_col.button(
                "取消", key=f"{key}_cancel_delete", use_container_width=True
            ):
                st.session_state.pop(f"{key}_confirm_delete", None)
                st.rerun()

