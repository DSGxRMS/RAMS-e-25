from setuptools import setup
import os
from glob import glob
package_name = 'sgmh_slam'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name, 'slam.slam_utils', 'slam.debug'],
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
    description='SGMH-SLAM: async ESEKF + registration-free multi-hypothesis localisation and mapping',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'hypothesis_node = sgmh_slam.hypothesis_node:main',
            'esekf_node = sgmh_slam.esekf_node:main',
        ],
    },
)

