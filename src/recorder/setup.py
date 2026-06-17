from setuptools import setup
import os
from glob import glob

package_name = 'recorder'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='daksh_gupta',
    maintainer_email='daksh_gupta@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'recording = recorder.recorder_node:main',
            'slam_node = recorder.slam_node:main',
            'landmark_mapper = recorder.landmark_mapper:main',
        ],
    },
)
