from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'formation_transition'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='adrian',
    maintainer_email='adrian.ahmadi97@gmail.com',
    description='Formation transition package for Crazyflie formations',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
        	'formation_manager = formation_transition.formation_manager:main',
            	'square_targets = formation_transition.square_targets:main',
            	'circle_targets = formation_transition.circle_targets:main',
            	'spiral_targets = formation_transition.spiral_targets:main',
            	'fire_search_formation_targets = formation_transition.fire_search_formation_targets:main',
            	'flight_logger = formation_transition.flight_logger:main',
        	'ai_camera_bridge = formation_transition.ai_camera_bridge:main',
        	'fire_detector = formation_transition.fire_detector:main',
        	#'mission_manager = formation_transition.mission_manager:main',
        ],
    },
)
