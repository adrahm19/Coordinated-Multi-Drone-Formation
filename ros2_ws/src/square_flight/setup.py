from setuptools import setup
import os
from glob import glob

package_name = 'square_flight'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='adrian',
    maintainer_email='adrian@todo.todo',
    description='Square flight node for Crazyflie using ROS2 services',
    license='TODO',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'square_node = square_flight.square_node:main',
            'four_cf_square_follow = square_flight.four_cf_square_follow:main',
            'four_cf_circle_follow = square_flight.four_cf_circle_follow:main',
            'five_cf_pentagon = square_flight.five_cf_pentagon:main',
            'seven_cf_dual_circle = square_flight.seven_cf_dual_circle:main',
            'sync_four_cf_square = square_flight.sync_four_cf_square:main',
            'formation_manager = square_flight.formation_manager:main',
        ],
    },
)

