import io
import json
import zipfile
import pytest
from PIL import Image
from app.services import storyboard as s

def image_bytes():
    out = io.BytesIO()
    Image.new('RGB', (800,800), 'white').save(out, 'PNG')
    return out.getvalue()

def project():
    return s.Project(title='测试', source_text='生活资料', shots=[s.Shot(id='01', narration='今天聊聊。', scene='厨房', prompt='普通中国家庭厨房')])

def test_docx_order():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        z.writestr('word/document.xml', '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>前文</w:t></w:r></w:p><w:tbl><w:tr><w:tc><w:p><w:r><w:t>口播</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>画面</w:t></w:r></w:p></w:tc></w:tr></w:tbl><w:p><w:r><w:t>后文</w:t></w:r></w:p></w:body></w:document>')
    assert s.extract_docx(buf.getvalue()) == '前文\n口播 | 画面\n后文'

def test_confirmation_changes():
    p = project()
    s.confirm(p)
    assert s.is_confirmed(p)
    p.shots[0].narration = '修改。'
    assert not s.is_confirmed(p)
    s.confirm(p)
    p.preset.font_size = 80
    assert not s.is_confirmed(p)

def test_missing_ref():
    p = project()
    p.shots[0].product_refs = ['missing.png']
    with pytest.raises(ValueError, match='参考'):
        s.confirm(p)

def test_roundtrip_copy(tmp_path):
    p = project()
    s.save_project(p, tmp_path)
    assert s.load_project(p.id, tmp_path) == p
    clone = s.copy_project(p, tmp_path)
    assert clone.id != p.id and clone.shots == p.shots
    assert not s.is_confirmed(clone)

def test_package_refs(tmp_path):
    p = project()
    ref = s.save_reference(p, '产品.png', image_bytes(), tmp_path)
    p.shots[0].product_refs = [ref]
    s.confirm(p)
    with zipfile.ZipFile(io.BytesIO(s.export_package(p, tmp_path))) as z:
        assert f'references/{ref}' in z.namelist()
        assert 'imagegen' in z.read('README.md').decode()
        assert str(tmp_path) not in z.read('manifest.json').decode()

def test_render_preflight(tmp_path):
    p = project()
    s.confirm(p)
    with pytest.raises(ValueError, match='图片'):
        s.validate_ready(p, tmp_path)
    s.save_shot_image(p, '01', image_bytes(), tmp_path)
    with pytest.raises(ValueError, match='imagegen'):
        s.validate_ready(p, tmp_path)
    p.imagegen_confirmed = True
    assert len(s.validate_ready(p, tmp_path)) == 1

def test_unsafe_package(tmp_path):
    p = project()
    s.confirm(p)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        z.writestr('../01.png', image_bytes())
    with pytest.raises(ValueError):
        s.import_images(p, buf.getvalue(), tmp_path)

def test_plan_parser():
    with pytest.raises(ValueError):
        s.parse_plan('{"shots":[]}', project())
    p = s.parse_plan(json.dumps({'shots':[{'id':'01','narration':'聊聊。','scene':'家里','prompt':'生活'}], 'adjustments':['已去除标题']}), project())
    assert p.shots[0].narration == '聊聊。'
    assert p.adjustments == ['已去除标题']

def test_paths(tmp_path):
    with pytest.raises(ValueError):
        s.load_project('../outside', tmp_path)

def test_presets(tmp_path):
    p = s.Preset(name='我的预设')
    s.save_preset(p, tmp_path)
    assert p in s.list_presets(tmp_path)
    with pytest.raises(ValueError):
        s.Preset(voice_name='edge:young')


def test_confirmation_survives_json_roundtrip():
    p = project()
    s.confirm(p)
    restored = s.Project.model_validate_json(p.model_dump_json())
    assert s.is_confirmed(restored)


def test_product_shot_requires_reference():
    p = project()
    p.shots[0].has_product = True
    with pytest.raises(ValueError, match='参考'):
        s.confirm(p)

def test_corrupted_stored_image_rejected(tmp_path):
    p = project()
    s.confirm(p)
    s.save_shot_image(p, '01', image_bytes(), tmp_path)
    p.imagegen_confirmed = True
    s.image_path(p, '01', tmp_path).write_bytes(b'broken image')
    with pytest.raises(ValueError, match='图片'):
        s.validate_ready(p, tmp_path)

def test_valid_partial_package_and_stale_package(tmp_path):
    p = project()
    s.confirm(p)
    with zipfile.ZipFile(io.BytesIO(s.export_package(p, tmp_path))) as z:
        manifest = z.read('manifest.json')
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w') as z:
        z.writestr('manifest.json', manifest)
        z.writestr('images/01.png', image_bytes())
    assert s.import_images(p, out.getvalue(), tmp_path) == 1
    p.shots[0].prompt = '更改画面'
    s.confirm(p)
    with pytest.raises(ValueError, match='旧方案'):
        s.import_images(p, out.getvalue(), tmp_path)

def test_blank_placeholder_cannot_be_confirmed():
    p = project()
    p.shots[0].narration = '请填写口播'
    with pytest.raises(ValueError, match='填写'):
        s.confirm(p)
