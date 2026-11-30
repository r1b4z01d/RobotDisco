from glob import glob

from setuptools import find_packages, setup

package_name = 'rd_base'

setup(
    name=package_name,
    version='2.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    tests_require=['pytest'], extras_require={'test': ['pytest']},
    maintainer='Bryan Ribas',
    maintainer_email='bryanribas@gmail.com',
    description='Robot Disco mobile base',
    license='CC-BY-NC-SA-4.0',
    entry_points={'console_scripts': ['hardware_watchdog = rd_base.hardware_watchdog:main', 'joy_guard = rd_base.joy_guard:main',
                                        'battery_monitor = rd_base.battery_monitor:main', 'arm_guard = rd_base.arm_guard:main',
                                        'odom_check = rd_base.odom_check:main']},
)
