import copy
import json
from pathlib import Path
import numpy as np
import pytest

from courtlens.court.calibrate import calibrate, _project_pose, CourtMapper, radial_model_covers_image
from courtlens.court.line_calibration import refine_with_lines
from courtlens.court.spec import get_spec
from courtlens.pipeline.wall_floor_sequence import _ground_point

ROOT=Path(__file__).parent/'fixtures'
POINTS=json.loads((ROOT/'amateur_calibration_source.json').read_text())['points']
LINES=json.loads((ROOT/'amateur_calibration_lines.json').read_text())['lines']
SPEC=get_spec('padel')


def error(result,key):
    uv,_=_project_pose(np.asarray([SPEC.keypoints[key].xyz],float),np.asarray(result.camera_matrix),
        np.asarray(result.rvec),np.asarray(result.tvec),np.asarray(result.dist_coeffs))
    return np.linalg.norm(uv[0]-POINTS[key])


@pytest.mark.parametrize('heldout',['service_nr','t_near'])
def test_source_line_stabilizes_missing_outer_landmark(heldout):
    points={k:v for k,v in POINTS.items() if k!=heldout};old=calibrate(SPEC,points,(1920,1080));before=copy.deepcopy(old)
    lines=copy.deepcopy(LINES);new,audit=refine_with_lines(SPEC,points,(1920,1080),lines,old)
    assert audit['status']=='refined' and audit['samples']==11
    assert error(new,heldout)<6 and error(new,heldout)<error(old,heldout)/2
    assert old==before and lines==LINES
    assert radial_model_covers_image(new.camera_matrix,new.dist_coeffs,(1920,1080))
    assert all(0<=x<=1 for x in audit['line_fractions'])


def test_floor_homography_and_camera_pose_describe_the_same_plane():
    from dataclasses import asdict
    new,audit=refine_with_lines(SPEC,POINTS,(1920,1080),LINES)
    assert audit['status']=='refined'
    c=asdict(new);pixels=np.asarray([[765.38,470.86],[952,862],[1200,700]],float)
    ground=CourtMapper(c).to_court(pixels)
    assert np.allclose(ground,np.asarray([_ground_point(p,c)[:2] for p in pixels]),atol=1e-6)
    assert np.allclose(np.asarray(new.h_image_from_court)@np.asarray(new.h_court_from_image),np.eye(3))


@pytest.mark.parametrize('case',['empty','rejected','uncertain','short_span','bad_sample','wrong_line'])
def test_insufficient_or_inconsistent_line_returns_original_without_mutation(case):
    old=calibrate(SPEC,POINTS,(1920,1080));before=copy.deepcopy(old);lines=copy.deepcopy(LINES)
    if case=='empty':lines=[]
    if case in ('rejected','uncertain'):lines[0]['status']=case
    if case=='short_span':lines[0]['points_px']=[[900+i,862] for i in range(7)]
    if case=='bad_sample':lines[0]['points_px'][5][1]+=50
    if case=='wrong_line':lines[0].update(start_key='service_fl',end_key='service_fr')
    new,audit=refine_with_lines(SPEC,POINTS,(1920,1080),lines,old)
    assert audit['status']=='abstained' and new is old and old==before


@pytest.mark.parametrize('case',['nonfinite','outside','too_few','zero_tolerance','elevated','same_endpoint'])
def test_invalid_line_observations_are_rejected(case):
    lines=copy.deepcopy(LINES)
    if case=='nonfinite':lines[0]['points_px'][0][0]=float('nan')
    if case=='outside':lines[0]['points_px'][0][0]=-1
    if case=='too_few':lines[0]['points_px']=lines[0]['points_px'][:3]
    if case=='zero_tolerance':lines[0]['tolerance_px']=0
    if case=='elevated':lines[0]['start_key']='post_top_l'
    if case=='same_endpoint':lines[0]['end_key']=lines[0]['start_key']
    with pytest.raises(ValueError):refine_with_lines(SPEC,POINTS,(1920,1080),lines)


def test_half_resolution_preserves_the_recovered_camera_geometry():
    points={k:(np.asarray(v)/2).tolist() for k,v in POINTS.items() if k!='service_nr'}
    lines=copy.deepcopy(LINES);lines[0]['points_px']=(np.asarray(lines[0]['points_px'])/2).tolist();lines[0]['tolerance_px']/=2
    new,audit=refine_with_lines(SPEC,points,(960,540),lines)
    full,_=refine_with_lines(SPEC,{k:v for k,v in POINTS.items() if k!='service_nr'},(1920,1080),LINES)
    assert audit['status']=='refined'
    assert np.allclose(new.camera_position,full.camera_position,atol=.01)
    assert np.allclose(new.dist_coeffs,full.dist_coeffs,atol=.002)


def test_second_camera_with_sparse_landmarks_abstains_without_replacing_pose():
    case=json.loads((ROOT/'amateur_calibration_line_control.json').read_text())
    old=calibrate(SPEC,case['points'],(1920,1080));before=copy.deepcopy(old)
    new,audit=refine_with_lines(SPEC,case['points'],(1920,1080),case['lines'],old)
    assert audit['status']=='abstained' and new is old and old==before


def test_homography_only_calibration_does_not_invent_an_initial_pose():
    points={k:POINTS[k] for k in ['service_fl','service_fr','service_nr','t_near']}
    old=calibrate(SPEC,points,(1920,1080))
    assert old.camera_matrix is None
    new,audit=refine_with_lines(SPEC,points,(1920,1080),LINES,old)
    assert new is old and audit['reason']=='no_initial_pose'
