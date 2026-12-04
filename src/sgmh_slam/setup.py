from setuptools import setup
import os
from glob import glob
package_name = 'sgmh_slam'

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
            'hypothesis_node = sgmh_slam.hypothesis_node:main',
            'sampler_worker = sgmh_slam.sampler_worker:main',
            'connector_worker = sgmh_slam.connector_worker:main',
            'visualizer = sgmh_slam.visualizer:main',
            'esekf_node = sgmh_slam.esekf_node:main',
            'slam_tracker = sgmh_slam.slam_tracker:main'
        ],
    },
)

