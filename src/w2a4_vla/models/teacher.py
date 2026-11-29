"""Frozen W4A4 teacher used by the paper's single-scale W2 student."""
from .grouped_teacher import GroupedTeacher

def load_teacher(root):
    teacher = GroupedTeacher(root)
    if teacher.manifest['stage'] != 'calibrate':
        raise ValueError('The paper uses the independently calibrated W4A4 teacher')
    return teacher
